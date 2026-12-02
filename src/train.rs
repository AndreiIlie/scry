use std::{
    io::Write,
    ops::ControlFlow,
    path::{Path, PathBuf},
};

use anyhow::Result;
use rusqlite::Connection;

use crate::{
    benchmark::{self, Skips},
    git::Repository,
    rank::model::{self, MIN_TRAINING_CASES, TrainingCase},
    semantic::{SemanticEncoder, cache::SemanticCache},
};

pub(crate) struct Training {
    cases: usize,
    imported: usize,
    git: usize,
    model: Option<PathBuf>,
    skips: Skips,
}

impl Training {
    pub(crate) fn write(&self, mut out: impl Write) -> Result<()> {
        if self.model.is_some() {
            writeln!(out, "Status: trained")?;
        } else {
            writeln!(
                out,
                "Status: baseline fallback (need at least {MIN_TRAINING_CASES} training cases)"
            )?;
        }
        writeln!(out, "Training cases: {}", self.cases)?;
        writeln!(out, "Imported cases: {}", self.imported)?;
        writeln!(out, "Git-message cases: {}", self.git)?;
        if let Some(path) = &self.model {
            writeln!(out, "Model: {}", path.display())?;
        }
        self.skips.write(out)
    }
}

/// Fit the newest usable cases, each ranked at its fix's first parent with full earlier history.
/// Too few cases remove any saved model, so lookups use the equal-weight baseline.
/// `progress` receives the number of cases collected after each one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train(
    repo: &Repository,
    db: &mut Connection,
    head: &str,
    semantic_cache: Option<SemanticCache>,
    encoder: &dyn SemanticEncoder,
    max_cases: usize,
    path: &Path,
    mut progress: impl FnMut(usize) -> Result<()>,
) -> Result<Training> {
    let history = db.transaction()?;
    let mut cases = Vec::new();
    let (mut imported, mut git) = (0, 0);
    let skips = benchmark::visit_cases(
        repo,
        &history,
        head,
        semantic_cache,
        encoder,
        true,
        |_, _, case, skips| {
            let (relevant, _) = benchmark::relevant(case.changes);
            if relevant.is_empty() {
                skips.add("no eligible parent paths", 1);
            } else if let Some(training) = TrainingCase::new(&case.scores, &relevant) {
                cases.push(training);
                progress(cases.len())?;
                if case.record.is_some() {
                    imported += 1;
                } else {
                    git += 1;
                }
            } else {
                skips.add("no non-relevant candidate paths", 1);
            }
            Ok(if cases.len() < max_cases {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            })
        },
    )?;
    drop(history); // End the read snapshot before fitting.
    let model = if cases.len() >= MIN_TRAINING_CASES {
        cases.reverse();
        let weights = model::fit(&cases.iter().collect::<Vec<_>>(), None);
        model::save(path, encoder.model_key(), cases.len(), head, &weights)?;
        Some(path.to_owned())
    } else {
        model::remove(path)?;
        None
    };
    Ok(Training {
        cases: cases.len(),
        imported,
        git,
        model,
        skips,
    })
}
