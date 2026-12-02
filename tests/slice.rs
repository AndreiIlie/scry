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
    for range in ["0-1", "3-2", "6-7", "1", "a-b"] {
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
