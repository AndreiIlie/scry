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
        let name = scope_name(node, text).filter(|_| declares(node));
        if let Some(name) = name.filter(|name| !name.trim().is_empty()) {
            if !scope.is_empty() {
                scope.push_str("::");
            }
            // Skeleton rows keep each field on one line.
            scope.push_str(&name.split_whitespace().collect::<Vec<_>>().join(" "));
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

/// A C or C++ type specifier without a body only names a type declared elsewhere.
fn declares(node: Node<'_>) -> bool {
    !matches!(
        node.kind(),
        "struct_specifier" | "class_specifier" | "enum_specifier" | "union_specifier"
    ) || node.child_by_field_name("body").is_some()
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

/// The first Rust attribute attached to `item`, even across comments between them.
fn attached_attribute(item: Node<'_>) -> Option<Node<'_>> {
    let parent = item.parent()?;
    let mut first = None;
    // One forward pass: stepping back sibling by sibling rescans the parent each time.
    for sibling in parent.named_children(&mut parent.walk()) {
        if sibling.id() == item.id() {
            return first;
        }
        match sibling.kind() {
            "attribute_item" => {
                first.get_or_insert(sibling);
            }
            "line_comment" | "block_comment" => {}
            _ => first = None,
        }
    }
    None
}

pub(crate) fn definition(node: Node<'_>, text: &str) -> Definition {
    let outer = declaration(node);
    let first = attached_attribute(outer).unwrap_or(outer);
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
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
