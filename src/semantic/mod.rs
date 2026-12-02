use anyhow::{Result, bail, ensure};
use half::f16;
use ndarray::Array2;

pub mod adapter;
pub(crate) mod cache;
pub mod encoder;
pub mod maxsim;
pub use encoder::OnnxEncoder;

pub trait SemanticEncoder: Sync {
    fn model_key(&self) -> Option<&str>;
    fn encode_query(&self, query: &str) -> Result<Array2<f32>>;
    fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Array2<f32>>>;
}

/// Injected by offline tests that exercise the lexical and history signals alone.
pub struct DisabledEncoder;

impl SemanticEncoder for DisabledEncoder {
    fn model_key(&self) -> Option<&str> {
        None
    }

    fn encode_query(&self, _: &str) -> Result<Array2<f32>> {
        bail!("semantic encoder is disabled")
    }

    fn encode_documents(&self, _: &[&str]) -> Result<Vec<Array2<f32>>> {
        bail!("semantic encoder is disabled")
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct ChunkEmbedding {
    pub rows: usize,
    pub dim: usize,
    pub data: Vec<u16>,
}

impl ChunkEmbedding {
    pub fn from_f32(matrix: &Array2<f32>) -> Self {
        Self {
            rows: matrix.nrows(),
            dim: matrix.ncols(),
            data: matrix.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
        }
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct FileChunks {
    pub chunks: Vec<ChunkEmbedding>,
}

impl FileChunks {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut bytes = u32::try_from(self.chunks.len())?.to_le_bytes().to_vec();
        for chunk in &self.chunks {
            ensure!(
                chunk.rows.checked_mul(chunk.dim) == Some(chunk.data.len())
                    && (chunk.dim > 0 || chunk.rows == 0),
                "invalid chunk shape"
            );
            bytes.extend(u32::try_from(chunk.rows)?.to_le_bytes());
            bytes.extend(u16::try_from(chunk.dim)?.to_le_bytes());
            for value in &chunk.data {
                bytes.extend(value.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    pub fn decode(mut bytes: &[u8]) -> Result<Self> {
        let count = u32::from_le_bytes(read_field(&mut bytes)?) as usize;
        ensure!(count <= bytes.len() / 6, "truncated chunk headers");
        let mut chunks = Vec::with_capacity(count);
        for _ in 0..count {
            let rows = u32::from_le_bytes(read_field(&mut bytes)?) as usize;
            let dim = usize::from(u16::from_le_bytes(read_field(&mut bytes)?));
            ensure!(dim > 0 || rows == 0, "invalid chunk dimension");
            let size = rows.checked_mul(dim).and_then(|n| n.checked_mul(2));
            let (values, rest) = size
                .and_then(|n| bytes.split_at_checked(n))
                .ok_or_else(|| anyhow::anyhow!("truncated chunk data"))?;
            let data = values
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect();
            chunks.push(ChunkEmbedding { rows, dim, data });
            bytes = rest;
        }
        ensure!(bytes.is_empty(), "trailing bytes in chunk data");
        Ok(Self { chunks })
    }
}

fn read_field<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N]> {
    let (field, rest) = bytes
        .split_first_chunk()
        .ok_or_else(|| anyhow::anyhow!("truncated chunk header"))?;
    *bytes = rest;
    Ok(*field)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn packed_format_is_little_endian_and_validated() {
        let file = FileChunks {
            chunks: vec![ChunkEmbedding::from_f32(&array![[1., -2.]])],
        };
        let bytes = [1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 60, 0, 192];
        assert_eq!(file.encode().unwrap(), bytes);
        assert_eq!(FileChunks::decode(&bytes).unwrap(), file);
        for length in 0..bytes.len() {
            assert!(FileChunks::decode(&bytes[..length]).is_err());
        }
        assert!(FileChunks::decode(&[0xff; 10]).is_err());
        assert!(FileChunks::decode(&[1, 0, 0, 0, 2, 0, 0, 0, 0, 0]).is_err());
        assert!(FileChunks::decode(&[bytes.as_slice(), &[0]].concat()).is_err());
        assert_eq!(FileChunks::decode(&[0; 4]).unwrap(), FileChunks::default());
    }
}
