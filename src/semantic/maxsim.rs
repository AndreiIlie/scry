use super::{ChunkEmbedding, FileChunks};
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use ndarray::{ArrayView2, Axis};
use rayon::prelude::*;
use std::sync::Arc;

pub fn maxsim_chunk(query: &ArrayView2<'_, f32>, chunk: &ChunkEmbedding) -> f32 {
    if query.is_empty()
        || chunk.rows == 0
        || chunk.dim != query.ncols()
        || chunk.rows.checked_mul(chunk.dim) != Some(chunk.data.len())
    {
        return 0.;
    }
    let tokens = chunk
        .data
        .as_slice()
        .reinterpret_cast::<half::f16>()
        .to_f32_vec();
    let document = ArrayView2::from_shape((chunk.rows, chunk.dim), &tokens).unwrap();
    // Each row of the product holds one query token's scores against all document tokens.
    let scores = query.dot(&document.t());
    scores
        .axis_iter(Axis(0))
        .map(|row| {
            row.iter()
                .copied()
                .filter(|v| v.is_finite())
                .reduce(f32::max)
                .unwrap_or(0.)
        })
        .sum()
}

pub fn score_files(
    query: &ArrayView2<'_, f32>,
    files: &[(Vec<u8>, Arc<FileChunks>)],
) -> Vec<(Vec<u8>, f64)> {
    score_with(query, files, |path, score, _| (path.to_vec(), score))
}

pub(crate) fn score_with<T: Send>(
    query: &ArrayView2<'_, f32>,
    files: &[(Vec<u8>, Arc<FileChunks>)],
    result: impl Fn(&[u8], f64, usize) -> T + Sync,
) -> Vec<T> {
    files
        .par_iter()
        .filter_map(|(path, file)| {
            let (index, best) = file
                .chunks
                .iter()
                .enumerate()
                .map(|(i, chunk)| (i, maxsim_chunk(query, chunk)))
                .reduce(|(index, best), (i, score)| {
                    let winner = if score > best || best.is_nan() {
                        i
                    } else {
                        index
                    };
                    (winner, best.max(score))
                })?;
            Some(result(path, f64::from(best), index))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn maxsim_selects_one_token_per_query_row_then_best_chunk() {
        let query = array![[1., 0.], [0., 1.]];
        let vectors = || ChunkEmbedding::from_f32(&array![[-3., 2.], [-1., -4.]]);
        assert_eq!(maxsim_chunk(&query.view(), &vectors()), 1.);
        let file = Arc::new(FileChunks {
            chunks: vec![vectors(), ChunkEmbedding::from_f32(&array![[2., 3.]])],
        });
        let files = vec![
            (b"a".to_vec(), file.clone()),
            (b"b".to_vec(), file),
            (b"c".to_vec(), Arc::default()),
        ];
        assert_eq!(
            score_files(&query.view(), &files),
            vec![(b"a".to_vec(), 5.), (b"b".to_vec(), 5.)]
        );
        for shape in [(0, 2), (1, 3)] {
            assert_eq!(maxsim_chunk(&Array2::zeros(shape).view(), &vectors()), 0.);
        }
        let empty = ChunkEmbedding::from_f32(&Array2::zeros((0, 2)));
        assert_eq!(maxsim_chunk(&query.view(), &empty), 0.);
        let mixed = ChunkEmbedding::from_f32(&array![[f32::NAN, 1.], [-3., -2.]]);
        assert_eq!(maxsim_chunk(&query.view(), &mixed), -5.);
    }
}
