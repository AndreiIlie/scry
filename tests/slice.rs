#[allow(dead_code)] // Other test files use the rest of the shared fixture.
mod common;

use anyhow::Result;
use common::Fixture;

#[test]
fn slice_reads_exact_bytes_and_lists_nested_declarations_in_order() -> Result<()> {
    let f = Fixture::new()?;
    let code = "@decorate\r\nclass Café:\r\n    def run(self):\r\n        return '✓'\r\n\r\ndef done(): pass";
    f.write("café.py", code.as_bytes())?;
    let slice = |args: &[&str]| {
        let mut command = vec!["slice", "café.py"];
        command.extend_from_slice(args);
        f.scry(&f.repo, &command)
    };
    assert_eq!(
        slice(&["--lines", "2-3"])?,
        "class Café:\r\n    def run(self):\r\n"
    );
    assert_eq!(slice(&["--lines", "6-6"])?, "def done(): pass");
    assert_eq!(
        slice(&["--lines", "4-99"])?,
        "        return '✓'\r\n\r\ndef done(): pass"
    );
    assert_eq!(
        slice(&["--symbol", "Café"])?,
        code.split_once("\r\n\r\n").unwrap().0
    );
    assert_eq!(
        slice(&["--symbol", "Café::run"])?,
        "    def run(self):\r\n        return '✓'"
    );
    assert_eq!(
        slice(&["--skeleton"])?,
        concat!(
            "1-4\tCafé\t@decorate class Café:\n",
            "3-4\tCafé::run\tdef run(self):\n",
            "6-6\tdone\tdef done():\n"
        )
    );
    for range in ["0-1", "3-2", "7-8", "1", "a-b"] {
        assert!(slice(&["--lines", range]).is_err());
    }
    assert!(slice(&["--symbol", "missing"]).is_err());
    assert!(slice(&[]).is_err());
    assert!(slice(&["--skeleton", "--lines", "1-2"]).is_err());

    f.write("guide.txt", b"first\nsecond")?;
    assert_eq!(
        f.scry(&f.repo, &["slice", "guide.txt", "--lines", "2-2"])?,
        "second"
    );
    Ok(())
}

#[test]
fn duplicate_symbols_report_ranges_and_long_definitions_are_complete() -> Result<()> {
    let f = Fixture::new()?;
    let long = format!("fn run() {{\n{}}}", "    work();\n".repeat(220));
    f.write("worker.rs", format!("{long}\nfn run() {{}}\n").as_bytes())?;
    let args = ["slice", "worker.rs", "--symbol", "run"];
    let err = f.scry(&f.repo, &args).unwrap_err().to_string();
    assert!(err.contains("1-222, 223-223"), "{err}");
    f.write("worker.rs", long.as_bytes())?;
    assert_eq!(f.scry(&f.repo, &args)?, long);
    Ok(())
}

#[test]
fn symbols_skip_type_references_keep_attributes_and_stay_on_one_row() -> Result<()> {
    let f = Fixture::new()?;
    let slice = |path: &str, args: &[&str]| {
        let mut command = vec!["slice", path];
        command.extend_from_slice(args);
        f.scry(&f.repo, &command)
    };
    f.write(
        "types.h",
        b"struct Cache;\nstruct Cache { int count; };\nstruct Cache *current;\n",
    )?;
    assert_eq!(
        slice("types.h", &["--symbol", "Cache"])?,
        "struct Cache { int count; };"
    );
    assert_eq!(
        slice("types.h", &["--skeleton"])?,
        "2-2\tCache\tstruct Cache\n"
    );

    let attributed = "#[cfg(feature = \"fast\")]\n// Behind its feature.\nfn refresh(x:\ti32) {}";
    f.write("cache.rs", attributed.as_bytes())?;
    assert_eq!(slice("cache.rs", &["--symbol", "refresh"])?, attributed);
    assert_eq!(
        slice("cache.rs", &["--skeleton"])?,
        "1-3\trefresh\tfn refresh(x: i32)\n"
    );

    f.write("styles.css", b".card,\n.panel { color: red; }\n")?;
    assert_eq!(
        slice("styles.css", &["--skeleton"])?,
        "1-2\t.card, .panel\t.card, .panel\n"
    );
    assert_eq!(
        slice("styles.css", &["--symbol", ".card, .panel"])?,
        ".card,\n.panel { color: red; }"
    );

    f.write("tables.toml", b"[\"one space\"]\n[\"one\tspace\"]\n")?;
    assert_eq!(
        slice("tables.toml", &["--symbol", "one\tspace"])?,
        "[\"one\tspace\"]\n"
    );
    f.write("config.json", br#"{"one space": 1, "one  space": 2}"#)?;
    assert_eq!(
        slice("config.json", &["--symbol", "one  space"])?,
        r#""one  space": 2"#
    );
    f.write("cache.ts", br#"function refresh(mode: "fast  path") {}"#)?;
    assert_eq!(
        slice("cache.ts", &["--skeleton"])?,
        "1-1\trefresh\tfunction refresh(mode: \"fast  path\")\n"
    );

    let large = format!("{}fn refresh() {{}}\n", "// generated\n".repeat(41_000));
    f.write("large.rs", large.as_bytes())?;
    assert_eq!(
        slice("large.rs", &["--symbol", "refresh"])?,
        "fn refresh() {}"
    );
    Ok(())
}
