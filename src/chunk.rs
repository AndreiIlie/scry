use std::ops::Range;
use std::path::Path;
use tree_sitter::{Language, Node, Parser};

pub const CHUNKER_VERSION: &str = "ast-v1";
const PARSE_LIMIT: usize = 512 * 1024;
const TARGET: usize = 1200;
const LIMIT: usize = 1900;

fn language(path: &str) -> Option<Language> {
    let extension = Path::new(path).extension()?.to_str()?.to_ascii_lowercase();
    let grammar = match extension.as_str() {
        "rs" => tree_sitter_rust::LANGUAGE,
        "py" | "pyi" => tree_sitter_python::LANGUAGE,
        "ts" | "mts" | "cts" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT,
        "tsx" => tree_sitter_typescript::LANGUAGE_TSX,
        "js" | "mjs" | "cjs" | "jsx" => tree_sitter_javascript::LANGUAGE,
        "go" => tree_sitter_go::LANGUAGE,
        "c" | "h" => tree_sitter_c::LANGUAGE,
        "cc" | "cpp" | "cxx" | "hh" | "hpp" | "hxx" => tree_sitter_cpp::LANGUAGE,
        "java" => tree_sitter_java::LANGUAGE,
        "cs" => tree_sitter_c_sharp::LANGUAGE,
        "rb" => tree_sitter_ruby::LANGUAGE,
        "php" => tree_sitter_php::LANGUAGE_PHP,
        "sh" | "bash" => tree_sitter_bash::LANGUAGE,
        "json" => tree_sitter_json::LANGUAGE,
        "toml" => tree_sitter_toml_ng::LANGUAGE,
        "md" | "markdown" => tree_sitter_md::LANGUAGE,
        "html" | "htm" => tree_sitter_html::LANGUAGE,
        "css" => tree_sitter_css::LANGUAGE,
        "yaml" | "yml" => tree_sitter_yaml::LANGUAGE,
        _ => return None,
    };
    Some(grammar.into())
}

fn suffix(value: &str, budget: usize) -> &str {
    &value[value.ceil_char_boundary(value.len().saturating_sub(budget))..]
}

fn declarator_name(mut node: Node<'_>) -> Option<Node<'_>> {
    loop {
        if let Some(inner) = node.child_by_field_name("declarator") {
            node = inner;
        } else if node.kind() == "parenthesized_declarator" {
            node = node.named_child(0)?;
        } else {
            return Some(node);
        }
    }
}

fn scope_name<'a>(node: Node<'_>, source: &'a str) -> Option<&'a str> {
    let name = match node.kind() {
        "impl_item" => node.child_by_field_name("type"),
        "function_definition" => node
            .child_by_field_name("name")
            .or_else(|| declarator_name(node.child_by_field_name("declarator")?)),
        "table" | "table_array_element" | "rule_set" => node.named_child(0),
        "section" => node.named_child(0)?.child_by_field_name("heading_content"),
        "element" | "script_element" | "style_element" => node.named_child(0)?.named_child(0),
        "block_mapping_pair" | "flow_pair" => node.child_by_field_name("key"),
        "pair" if node.parent()?.kind() == "object" => node.child_by_field_name("key"),
        "variable_declarator"
            if matches!(
                node.child_by_field_name("value")?.kind(),
                "arrow_function" | "function_expression"
            ) =>
        {
            node.child_by_field_name("name")
        }
        "function_item"
        | "mod_item"
        | "trait_item"
        | "struct_item"
        | "enum_item"
        | "function_declaration"
        | "generator_function_declaration"
        | "method_definition"
        | "class_definition"
        | "class_declaration"
        | "abstract_class_declaration"
        | "namespace_definition"
        | "namespace_declaration"
        | "file_scoped_namespace_declaration"
        | "class_specifier"
        | "struct_specifier"
        | "enum_specifier"
        | "union_specifier"
        | "method_declaration"
        | "constructor_declaration"
        | "compact_constructor_declaration"
        | "destructor_declaration"
        | "record_declaration"
        | "struct_declaration"
        | "enum_declaration"
        | "interface_declaration"
        | "trait_declaration"
        | "internal_module"
        | "module_declaration"
        | "type_spec"
        | "type_alias_declaration"
        | "module"
        | "class"
        | "method"
        | "singleton_method" => node.child_by_field_name("name"),
        _ => None,
    }?;
    Some(source[name.byte_range()].trim().trim_matches('"'))
}

fn extend_scope(scope: &str, name: &str) -> String {
    let name = suffix(name, 112);
    if scope.is_empty() || name.len() == 112 {
        return name.to_owned();
    }
    suffix(&format!("{scope}::{name}"), 112).to_owned()
}

struct Chunks<'a> {
    file: &'a str,
    output: Vec<String>,
    pending: String,
    scope: String,
}

impl Chunks<'_> {
    fn header_len(&self, scope: &str) -> usize {
        "File: \n\n".len()
            + self.file.len()
            + if scope.is_empty() {
                0
            } else {
                "\nScope: ".len() + scope.len()
            }
    }

    fn flush(&mut self) {
        if !self.pending.trim().is_empty() {
            let mut chunk = format!("File: {}", self.file);
            if !self.scope.is_empty() {
                chunk.push_str("\nScope: ");
                chunk.push_str(&self.scope);
            }
            chunk.push_str("\n\n");
            chunk.push_str(&self.pending);
            self.output.push(chunk);
        }
        self.pending.clear();
    }

    fn append(&mut self, scope: &str, source: &str) {
        if self.scope != scope
            || self.header_len(scope) + self.pending.len() + source.len() > TARGET
        {
            self.flush();
            self.scope.clear();
            self.scope.push_str(scope);
        }
        self.pending.push_str(source);
    }

    fn split_text(&mut self, scope: &str, mut source: &str) {
        let header = self.header_len(scope);
        while source.len() + header > TARGET {
            let target = source.floor_char_boundary(TARGET - header);
            let window = &source[..target];
            let line_end = window.rfind('\n').map(|offset| offset + 1);
            let paragraph_end = line_end.and_then(|end| {
                let mut offset = end;
                for line in window[..end].split_inclusive('\n').rev() {
                    if line.trim().is_empty() {
                        return Some(offset);
                    }
                    offset -= line.len();
                }
                None
            });
            let end = paragraph_end.or(line_end).unwrap_or_else(|| {
                // Keep a single long line intact if it still fits under the hard cap.
                let hard = source.floor_char_boundary((LIMIT - header).min(source.len()));
                source[..hard].find('\n').map_or(hard, |offset| offset + 1)
            });
            self.append(scope, &source[..end]);
            source = &source[end..];
        }
        self.append(scope, source);
    }
}

enum Part<'tree> {
    Node(Node<'tree>, usize, String),
    Text(Range<usize>, String),
}

fn parse(path: &str, text: &str, chunks: &mut Chunks<'_>) -> Option<()> {
    let mut parser = Parser::new();
    parser.set_language(&language(path)?).ok()?;
    let tree = parser.parse(text, None)?;
    let root = tree.root_node();
    let errors: usize = root
        .named_children(&mut root.walk())
        .filter(Node::is_error)
        .map(|child| child.byte_range().len())
        .sum();
    if root.is_error() || errors > text.len() / 2 {
        return None;
    }

    let mut stack = vec![Part::Node(root, 0, String::new())];
    while let Some(part) = stack.pop() {
        let (node, start, mut scope) = match part {
            Part::Node(node, start, scope) => (node, start, scope),
            Part::Text(range, scope) => {
                chunks.split_text(&scope, &text[range]);
                continue;
            }
        };
        if let Some(name) = scope_name(node, text).filter(|name| !name.is_empty()) {
            scope = extend_scope(&scope, name);
        }
        let source = &text[start..node.end_byte()];
        let wrapper = matches!(
            node.kind(),
            "export_statement"
                | "decorated_definition"
                | "template_declaration"
                | "type_declaration"
                | "lexical_declaration"
                | "variable_declaration"
                | "document"
                | "block_node"
                | "block_mapping"
                | "object"
                | "flow_node"
        );
        if node.named_child_count() == 0
            || (node != root && !wrapper && source.len() + chunks.header_len(&scope) <= TARGET)
        {
            chunks.split_text(&scope, source);
            continue;
        }
        // Split on named children. Include unnamed tokens, leading comments, and whitespace
        // between siblings exactly once. Use a stack so deep expressions do not recurse.
        let base = stack.len();
        let mut cursor = start;
        let mut sibling_scope = scope.clone();
        for child in node.named_children(&mut node.walk()) {
            if child.kind().contains("comment") {
                continue;
            }
            stack.push(Part::Node(child, cursor, sibling_scope.clone()));
            cursor = child.end_byte();
            if (child.kind() == "file_scoped_namespace_declaration"
                || (child.kind() == "namespace_definition"
                    && child.child_by_field_name("body").is_none()))
                && let Some(name) = scope_name(child, text)
            {
                sibling_scope = extend_scope(&scope, name);
            }
        }
        if cursor < node.end_byte() {
            stack.push(Part::Text(cursor..node.end_byte(), sibling_scope));
        }
        stack[base..].reverse();
    }
    Some(())
}

pub fn chunk_file(path: &[u8], bytes: &[u8]) -> Vec<String> {
    let Some(text) = crate::index::text(bytes) else {
        return vec![];
    };
    if text.trim().is_empty() {
        return vec![];
    }
    let path = String::from_utf8_lossy(path);
    let mut chunks = Chunks {
        file: suffix(&path, 120),
        output: Vec::new(),
        pending: String::new(),
        scope: String::new(),
    };
    if text.len() > PARSE_LIMIT || parse(&path, text, &mut chunks).is_none() {
        chunks.split_text("", text);
    }
    chunks.flush();
    chunks.output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_use_declared_names_across_grammars() {
        for (path, code, scope) in [
            ("code.rs", "fn refresh() {}", "refresh"),
            ("code.py", "def refresh():\n    pass", "refresh"),
            ("code.ts", "export function refresh(): void {}", "refresh"),
            (
                "code.tsx",
                "export function Refresh() {return <p/>}",
                "Refresh",
            ),
            ("code.JS", "const refresh = () => {};", "refresh"),
            ("code.go", "package main\nfunc Refresh() {}", "Refresh"),
            ("code.c", "int *refresh(void) { return 0; }", "refresh"),
            (
                "code.cpp",
                "int Cache::refresh() { return 0; }",
                "Cache::refresh",
            ),
            ("code.java", "class Refresh {}", "Refresh"),
            ("code.cs", "namespace Lib; class Refresh {}", "Lib::Refresh"),
            ("code.rb", "module Refresh\nend", "Refresh"),
            ("code.php", "<?php function refresh() {}", "refresh"),
            ("code.sh", "refresh() { true; }", "refresh"),
            ("code.json", r#"{"refresh": {}}"#, "refresh"),
            ("code.toml", "[cache.refresh]\ncount = 1", "cache.refresh"),
            ("code.md", "# Refresh\n\nBody", "Refresh"),
            ("code.html", "<main>Refresh</main>", "main"),
            ("code.css", ".refresh { color: red }", ".refresh"),
            ("code.yml", "refresh:\n  count: 1", "refresh"),
        ] {
            let chunks = chunk_file(path.as_bytes(), code.as_bytes());
            let header = format!("File: {path}\nScope: {scope}\n\n");
            assert!(
                chunks.iter().any(|c| c.starts_with(&header)),
                "{path}: {chunks:?}"
            );
        }
    }

    fn bodies(chunks: &[String]) -> String {
        chunks
            .iter()
            .map(|chunk| chunk.split_once("\n\n").unwrap().1)
            .collect()
    }

    #[test]
    fn nested_scopes_keep_source_comments_and_adjacent_statements() {
        let statements = "        ping();\n".repeat(220);
        let source = format!(
            "impl Cache {{\n    /// Update the cache.\n    fn refresh() {{\n{statements}    }}\n}}\n"
        );
        let chunks = chunk_file(b"cache.rs", source.as_bytes());
        let compact = |s: &str| s.split_whitespace().collect::<String>();
        assert_eq!(compact(&source), compact(&bodies(&chunks)));
        for chunk in chunks.iter().filter(|c| c.contains("ping();")) {
            assert!(chunk.starts_with("File: cache.rs\nScope: Cache::refresh\n\n"));
        }
        assert!(
            chunks
                .iter()
                .any(|c| c.contains("ping();\n        ping();"))
        );
        assert!(
            chunks
                .iter()
                .any(|c| c.contains("/// Update the cache.\n    fn refresh"))
        );
        assert!(chunks.iter().all(|c| c.len() <= LIMIT));
    }

    #[test]
    fn long_headers_and_dense_unicode_lines_keep_the_tail() {
        let outer = "Outer".repeat(60);
        let inner = "réparer".repeat(30);
        let path = format!("{}/long.rs", "é".repeat(200));
        let body = format!("{}SEARCH_TAIL", "!?あ".repeat(2600));
        let source = format!("impl {outer} {{ fn {inner}() {{ let text = \"{body}\"; }} }}");
        let chunks = chunk_file(path.as_bytes(), source.as_bytes());
        assert!(chunks.iter().all(|chunk| {
            let (header, _) = chunk.split_once("\n\n").unwrap();
            header.len() + 2 <= 256 && chunk.len() <= LIMIT && header.contains("/long.rs")
        }));
        let with_text: Vec<_> = chunks.iter().filter(|c| c.contains("!?あ")).collect();
        assert!(with_text.len() > 2);
        assert!(
            with_text
                .iter()
                .all(|c| c.contains(&format!("Scope: {}\n", suffix(&inner, 112))))
        );
        assert!(bodies(&chunks).contains(&body));
    }

    #[test]
    fn fallback_splits_invalid_syntax_unknown_extensions_and_large_files() {
        let dense = format!("paragraph\n\n{}SEARCH_TAIL", "!".repeat(4500));
        let chunks = chunk_file(b"guide.txt", dense.as_bytes());
        assert!(chunks.len() > 2);
        assert!(
            chunks
                .iter()
                .all(|c| c.len() <= LIMIT && c.starts_with("File: guide.txt\n\n"))
        );
        assert_eq!(bodies(&chunks), dense);
        let malformed = format!("fn keep() {{}}\n{}", "@".repeat(4500));
        let parsed = chunk_file(b"bad.rs", malformed.as_bytes());
        assert!(parsed.iter().all(|c| c.starts_with("File: bad.rs\n\n")));
        assert_eq!(bodies(&parsed), malformed);
        let large = format!("fn refresh() {{}}\n{}", "x".repeat(PARSE_LIMIT));
        let plain = chunk_file(b"large.rs", large.as_bytes());
        assert!(plain.iter().all(|c| c.starts_with("File: large.rs\n\n")));
        assert_eq!(bodies(&plain), large);
    }

    #[test]
    fn ignores_ineligible_content() {
        for bytes in [&b""[..], b" \t\r\n", b"a\0b", &[0xFF]] {
            assert!(chunk_file(b"file.txt", bytes).is_empty());
        }
    }
}
