//! Turning measurements into the tables printed at the end of a session.

use std::ops::RangeInclusive;

use crate::catalog::Tool;
use crate::measure::Measurement;
use crate::prefix::expected_attempts;

/// Aggregate results for one tool across all rounds.
pub struct ToolSummary<'a> {
    pub tool: &'a Tool,
    pub runs: usize,
    pub hits: usize,
    pub mean_rate: f64,
    pub standard_deviation: f64,
    pub min_rate: f64,
    pub max_rate: f64,
}

/// Summarize each tool, keeping catalog order. Tools with no runs are skipped.
pub fn summarize<'a>(tools: &'a [Tool], measurements: &[Measurement]) -> Vec<ToolSummary<'a>> {
    tools
        .iter()
        .filter_map(|tool| {
            let runs: Vec<&Measurement> = measurements
                .iter()
                .filter(|measurement| measurement.tool == tool.name)
                .collect();

            if runs.is_empty() {
                return None;
            }

            let rates: Vec<f64> = runs.iter().map(|run| run.rate()).collect();
            let hits = runs.iter().map(|run| run.outcome.hits).sum();

            Some(ToolSummary {
                tool,
                runs: rates.len(),
                hits,
                mean_rate: mean(&rates),
                standard_deviation: standard_deviation(&rates),
                min_rate: rates.iter().copied().fold(f64::INFINITY, f64::min),
                max_rate: rates.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            })
        })
        .collect()
}

pub fn print_rates(summaries: &[ToolSummary]) {
    let fastest = summaries
        .iter()
        .map(|summary| summary.mean_rate)
        .fold(0.0, f64::max);

    let mut table = Table::new([
        "tool",
        "device",
        "runs",
        "hits",
        "mean",
        "sd",
        "min",
        "max",
        "vs fastest",
    ]);

    for summary in summaries {
        table.row(vec![
            summary.tool.name.clone(),
            summary.tool.device.clone(),
            summary.runs.to_string(),
            summary.hits.to_string(),
            format_rate(summary.mean_rate),
            format_rate(summary.standard_deviation),
            format_rate(summary.min_rate),
            format_rate(summary.max_rate),
            format!("{:.3}x", summary.mean_rate / fastest),
        ]);
    }

    println!("{table}");
}

/// Mean time to a hit at each prefix length, from each tool's mean rate.
pub fn print_expected_times(summaries: &[ToolSummary], lengths: RangeInclusive<usize>) {
    let tool_names = summaries.iter().map(|summary| summary.tool.name.clone());
    let mut table = Table::new(std::iter::once("chars".to_string()).chain(tool_names));

    for length in lengths {
        let mut row = vec![length.to_string()];

        row.extend(
            summaries
                .iter()
                .map(|summary| format_duration(expected_attempts(length) / summary.mean_rate)),
        );

        table.row(row);
    }

    println!("{table}");
    println!("these are means: 63% chance of a hit by the expected time, 95% by three times it");
}

/// Keys per second with an SI prefix, such as `12.51 G/s`.
pub fn format_rate(rate: f64) -> String {
    const UNITS: [(f64, &str); 4] = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")];

    match UNITS.iter().find(|(scale, _)| rate >= *scale) {
        Some((scale, unit)) => format!("{:.2} {unit}/s", rate / scale),
        None => format!("{rate:.0} /s"),
    }
}

/// A duration in the largest unit that keeps it readable.
fn format_duration(seconds: f64) -> String {
    const UNITS: [(f64, &str); 5] = [
        (365.25 * 86_400.0, "years"),
        (86_400.0, "days"),
        (3_600.0, "hours"),
        (60.0, "min"),
        (1.0, "s"),
    ];

    if !seconds.is_finite() {
        return "never".to_string();
    }

    match UNITS.iter().find(|(scale, _)| seconds >= *scale) {
        Some((scale, unit)) => format!("{:.1} {unit}", seconds / scale),
        None => format!("{:.0} ms", seconds * 1_000.0),
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Sample standard deviation; zero for a single run.
fn standard_deviation(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }

    let mean = mean(values);
    let squares: f64 = values.iter().map(|value| (value - mean).powi(2)).sum();

    (squares / (values.len() - 1) as f64).sqrt()
}

/// A plain text table: first column left-aligned, the rest right-aligned.
struct Table {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn new(headers: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            headers: headers.into_iter().map(Into::into).collect(),
            rows: Vec::new(),
        }
    }

    fn row(&mut self, cells: Vec<String>) {
        self.rows.push(cells);
    }

    fn widths(&self) -> Vec<usize> {
        (0..self.headers.len())
            .map(|column| {
                std::iter::once(&self.headers)
                    .chain(&self.rows)
                    .map(|cells| cells[column].len())
                    .max()
                    .unwrap_or(0)
            })
            .collect()
    }
}

impl std::fmt::Display for Table {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let widths = self.widths();

        for cells in std::iter::once(&self.headers).chain(&self.rows) {
            for (column, (cell, width)) in cells.iter().zip(&widths).enumerate() {
                if column == 0 {
                    write!(formatter, "{cell:<width$}")?;
                } else {
                    write!(formatter, "  {cell:>width$}")?;
                }
            }

            writeln!(formatter)?;
        }

        Ok(())
    }
}
