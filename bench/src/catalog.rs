//! The generators to benchmark, loaded from `tools.toml`.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::prefix::Prefix;

const PREFIX_PLACEHOLDER: &str = "{prefix}";
const OUT_PLACEHOLDER: &str = "{out}";

/// Every generator the bench knows about, with paths resolved.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    /// Directories prepended to PATH so tools can find shared libraries.
    #[serde(default)]
    library_paths: Vec<PathBuf>,

    #[serde(rename = "tool")]
    pub tools: Vec<Tool>,
}

/// One generator and how to launch it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    pub name: String,
    pub device: String,
    program: PathBuf,
    args: Vec<String>,
}

impl Catalog {
    /// Read the catalog and check that every tool can actually be launched.
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;

        let mut catalog: Self =
            toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;

        let base = path.parent().unwrap_or(Path::new("."));
        catalog.resolve_paths(base)?;

        for tool in &catalog.tools {
            tool.validate()?;
        }

        Ok(catalog)
    }

    /// Keep only the named tools, in the order the catalog lists them.
    /// An empty selection keeps everything.
    pub fn select(mut self, names: &[String]) -> Result<Self> {
        if names.is_empty() {
            return Ok(self);
        }

        if let Some(unknown) = names.iter().find(|name| !self.contains(name)) {
            let known: Vec<&str> = self.tools.iter().map(|tool| tool.name.as_str()).collect();
            bail!(
                "no tool named '{unknown}'; known tools are {}",
                known.join(", ")
            );
        }

        self.tools.retain(|tool| names.contains(&tool.name));

        Ok(self)
    }

    /// The PATH value tools are launched with.
    pub fn search_path(&self) -> Result<OsString> {
        let inherited = std::env::var_os("PATH").unwrap_or_default();

        let directories = self
            .library_paths
            .iter()
            .cloned()
            .chain(std::env::split_paths(&inherited));

        std::env::join_paths(directories).context("building PATH for the tools")
    }

    fn contains(&self, name: &str) -> bool {
        self.tools.iter().any(|tool| tool.name == name)
    }

    fn resolve_paths(&mut self, base: &Path) -> Result<()> {
        for directory in &mut self.library_paths {
            *directory = absolute(base, directory)?;
        }

        for tool in &mut self.tools {
            tool.program = absolute(base, &tool.program)?;
        }

        Ok(())
    }
}

impl Tool {
    pub fn program(&self) -> &Path {
        &self.program
    }

    /// The tool's arguments for one run, with placeholders filled in.
    pub fn args(&self, prefix: &Prefix, out: &Path) -> Vec<String> {
        let out = out.display().to_string();

        self.args
            .iter()
            .map(|arg| {
                arg.replace(PREFIX_PLACEHOLDER, prefix.as_str())
                    .replace(OUT_PLACEHOLDER, &out)
            })
            .collect()
    }

    fn validate(&self) -> Result<()> {
        if !self.program.is_file() {
            bail!(
                "{}: {} does not exist; build or download it first",
                self.name,
                self.program.display()
            );
        }

        if !self.args.iter().any(|arg| arg.contains(PREFIX_PLACEHOLDER)) {
            bail!("{}: its args never mention {PREFIX_PLACEHOLDER}", self.name);
        }

        Ok(())
    }
}

fn absolute(base: &Path, path: &Path) -> Result<PathBuf> {
    std::path::absolute(base.join(path)).with_context(|| format!("resolving {}", path.display()))
}
