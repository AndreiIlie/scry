use std::ops::Range;

use anyhow::Result;
use tree_sitter::{Node, Tree};

use super::{scope_name, sibling_namespace};

/// Walk all declarations, including children of definitions that fit in a single embedding.
pub(crate) fn visit<'tree>(
    tree: &'tree Tree,
    text: &str,
    mut emit: impl FnMut(Node<'tree>, &str) -> Result<()>,
) -> Result<()> {
    let mut cursor = tree.walk();
    let mut scope = String::new();
    let mut parents = Vec::new();
    let mut parent_len = 0;
    loop {
        let node = cursor.node();
        let namespace = sibling_namespace(node);
        if namespace {
            scope.truncate(parent_len);
        }
        let mut restore = scope.len();
        if let Some(name) = scope_name(node, text).filter(|name| !name.is_empty()) {
            if !scope.is_empty() {
                scope.push_str("::");
            }
            scope.push_str(name);
            emit(node, &scope)?;
            if namespace {
                restore = scope.len();
            }
        }
        if cursor.goto_first_child() {
            parents.push((parent_len, restore));
            parent_len = scope.len();
            continue;
        }
        loop {
            scope.truncate(restore);
            if cursor.goto_next_sibling() {
                break;
            }
            if !cursor.goto_parent() {
                return Ok(());
            }
            (parent_len, restore) = parents.pop().expect("parent cursor has a scope");
        }
    }
}

fn declaration(mut node: Node<'_>) -> Node<'_> {
    while let Some(parent) = node.parent() {
        let wraps = match parent.kind() {
            "export_statement" | "decorated_definition" | "template_declaration" => true,
            "lexical_declaration" | "variable_declaration" | "type_declaration" => {
                parent
                    .named_children(&mut parent.walk())
                    .filter(|child| !child.is_extra())
                    .take(2)
                    .count()
                    == 1
            }
            _ => false,
        };
        if !wraps {
            break;
        }
        node = parent;
    }
    node
}

pub(crate) struct Definition {
    pub bytes: Range<usize>,
    pub first_line: usize,
    pub last_line: usize,
}

pub(crate) fn definition(node: Node<'_>, text: &str) -> Definition {
    let outer = declaration(node);
    let mut first = outer;
    while let Some(attribute) = first
        .prev_named_sibling()
        .filter(|n| n.kind() == "attribute_item")
    {
        first = attribute;
    }
    let start = first.start_byte();
    let line_start = start - first.start_position().column;
    let start = if text[line_start..start].trim().is_empty() {
        line_start
    } else {
        start
    };
    // C and C++ model the terminator of a standalone type definition as a sibling.
    let last = if matches!(
        outer.kind(),
        "struct_specifier" | "class_specifier" | "enum_specifier" | "union_specifier"
    ) {
        outer
            .next_sibling()
            .filter(|n| n.kind() == ";")
            .unwrap_or(outer)
    } else {
        outer
    };
    let end = last.end_position();
    Definition {
        bytes: start..last.end_byte(),
        first_line: first.start_position().row + 1,
        last_line: end.row + usize::from(end.column != 0),
    }
}

/// Keep declaration headers on one skeleton line, stopping before their AST body.
pub(crate) fn signature(node: Node<'_>, text: &str) -> String {
    let outer = declaration(node);
    let end = match node.kind() {
        "element" | "script_element" | "style_element" | "section" => {
            node.named_child(0).map(|child| child.end_byte())
        }
        "table" | "table_array_element" => node
            .children(&mut node.walk())
            .find(|child| matches!(child.kind(), "]" | "]]"))
            .map(|child| child.end_byte()),
        "pair" | "block_mapping_pair" | "flow_pair" => {
            node.child_by_field_name("key").map(|key| key.end_byte())
        }
        "variable_declarator" => node
            .child_by_field_name("value")
            .and_then(|value| value.child_by_field_name("body"))
            .map(|body| body.start_byte()),
        "rule_set" => node.named_child(0).map(|selector| selector.end_byte()),
        "type_spec" => node.child_by_field_name("type").and_then(|ty| {
            ty.children(&mut ty.walk())
                .find(|child| matches!(child.kind(), "field_declaration_list" | "{"))
                .map(|child| child.start_byte())
        }),
        _ => node
            .child_by_field_name("body")
            .map(|body| body.start_byte()),
    }
    .unwrap_or(node.end_byte());
    text[outer.start_byte()..end]
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}
