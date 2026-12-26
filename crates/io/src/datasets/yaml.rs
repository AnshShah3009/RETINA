//! The part of YAML that calibration files use.
//!
//! Mappings nested by indentation, lists in brackets over any number of lines,
//! lists of `- ` items (also `- - ` for a list in a list), quoted strings,
//! comments, and the header and tags of OpenCV's files. Anchors, block strings
//! and mappings in braces or within an item are not understood; a value of that kind stays a string, so it only matters if it is
//! asked for.

use crate::datasets::parse_f64;
use cv_core::{Error, Result};
use std::fs;
use std::path::Path;

/// How deep values may be nested. Calibration files need four levels.
const MAX_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Value {
    Text(String),
    List(Vec<Value>),
    Map(Vec<(String, Value)>),
}

/// A mapping together with its place, for error messages.
#[derive(Clone)]
pub(super) struct Map {
    pub ctx: String,
    pub entries: Vec<(String, Value)>,
}

impl Map {
    /// Read a file whose top level is a mapping.
    pub fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let ctx = path.display().to_string();
        match parse(&text) {
            Ok(Value::Map(entries)) => Ok(Self { ctx, entries }),
            Ok(_) => Err(Error::ParseError(format!("{ctx}: no `key: value` lines"))),
            Err((line, why)) => Err(Error::ParseError(format!("{ctx}: line {line}: {why}"))),
        }
    }

    fn get(&self, key: &str) -> Option<&Value> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    fn require(&self, key: &str) -> Result<&Value> {
        self.get(key)
            .ok_or_else(|| Error::ParseError(format!("{}: no entry {key:?}", self.ctx)))
    }

    /// The mapping under `key`.
    pub fn map(&self, key: &str) -> Result<Self> {
        match self.require(key)? {
            Value::Map(entries) => Ok(Self {
                ctx: format!("{}: {key}", self.ctx),
                entries: entries.clone(),
            }),
            _ => Err(Error::ParseError(format!(
                "{}: {key} has no entries",
                self.ctx
            ))),
        }
    }

    pub fn text(&self, key: &str) -> Result<&str> {
        match self.require(key)? {
            Value::Text(text) if !text.is_empty() => Ok(text),
            _ => Err(Error::ParseError(format!(
                "{}: {key} is not a single value",
                self.ctx
            ))),
        }
    }

    pub fn number(&self, key: &str) -> Result<f64> {
        parse_f64(self.text(key)?, &format!("{}: {key}", self.ctx))
    }

    pub fn optional_number(&self, key: &str) -> Result<Option<f64>> {
        self.contains(key).then(|| self.number(key)).transpose()
    }

    /// The numbers of a list, row after row if it is a list of lists.
    pub fn numbers(&self, key: &str) -> Result<Vec<f64>> {
        fn collect(value: &Value, ctx: &str, out: &mut Vec<f64>) -> Result<()> {
            match value {
                Value::Text(text) => out.push(parse_f64(text, ctx)?),
                Value::List(items) => {
                    for item in items {
                        collect(item, ctx, out)?;
                    }
                }
                Value::Map(_) => {
                    return Err(Error::ParseError(format!("{ctx} is not a list of numbers")));
                }
            }
            Ok(())
        }
        let mut out = Vec::new();
        collect(
            self.require(key)?,
            &format!("{}: {key}", self.ctx),
            &mut out,
        )?;
        Ok(out)
    }
}

/// What is wrong, and in which line.
type Failure = (usize, String);

struct Line<'a> {
    number: usize,
    indent: usize,
    text: &'a str,
}

fn parse(text: &str) -> std::result::Result<Value, Failure> {
    let mut lines = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim_end();
        let content = line.trim_start_matches(' ');
        if content.is_empty() || content.starts_with('%') || content == "---" || content == "..." {
            continue;
        }
        if content.starts_with('\t') {
            return Err((i + 1, "a tab in the indentation".into()));
        }
        lines.push(Line {
            number: i + 1,
            indent: line.len() - content.len(),
            text: content,
        });
    }
    let first = lines.first().map(|line| line.indent);
    let mut parser = Parser { lines, next: 0 };
    let value = match first {
        Some(indent) => parser.block(indent, 0)?,
        None => Value::Map(Vec::new()),
    };
    match parser.lines.get(parser.next) {
        Some(line) => Err((line.number, "the indentation fits no line above".into())),
        None => Ok(value),
    }
}

/// Cut a comment off: a `#` outside of quotes, at the start or after a space.
fn strip_comment(line: &str) -> &str {
    let mut quote = None;
    let mut previous = ' ';
    for (i, c) in line.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '#' && previous.is_whitespace() => return &line[..i],
            // An apostrophe within a word is not a quote.
            None if (c == '"' || c == '\'') && !previous.is_alphanumeric() => quote = Some(c),
            None => {}
        }
        previous = c;
    }
    line
}

/// Split `key: value`. The colon counts only before a space or the end.
fn split_key(text: &str) -> Option<(&str, &str)> {
    let end = text
        .char_indices()
        .find(|&(i, c)| c == ':' && text[i + 1..].chars().next().is_none_or(char::is_whitespace))?
        .0;
    Some((unquote(text[..end].trim()), text[end + 1..].trim()))
}

fn unquote(text: &str) -> &str {
    for quote in ['"', '\''] {
        if let Some(inner) = text.strip_prefix(quote).and_then(|t| t.strip_suffix(quote)) {
            return inner;
        }
    }
    text
}

/// The content of a `- ` item.
fn list_item(text: &str) -> Option<&str> {
    match text.strip_prefix('-')? {
        "" => Some(""),
        rest => rest.strip_prefix(' ').map(str::trim),
    }
}

struct Parser<'a> {
    lines: Vec<Line<'a>>,
    next: usize,
}

impl Parser<'_> {
    /// The value that starts at the next line, which is indented by `indent`.
    fn block(&mut self, indent: usize, depth: usize) -> std::result::Result<Value, Failure> {
        let first = &self.lines[self.next];
        if depth > MAX_DEPTH {
            return Err((first.number, "nested too deeply".into()));
        }
        if first.text.starts_with('[') {
            self.next += 1;
            return self.brackets(first.number, first.text, depth);
        }
        if list_item(first.text).is_some() {
            return self.list(indent, depth);
        }

        let mut entries: Vec<(String, Value)> = Vec::new();
        while let Some(line) = self.lines.get(self.next).filter(|l| l.indent == indent) {
            let Some((key, value)) = split_key(line.text) else {
                return Err((line.number, format!("{:?} is not `key: value`", line.text)));
            };
            if entries.iter().any(|(k, _)| k == key) {
                return Err((line.number, format!("second entry {key:?}")));
            }
            self.next += 1;
            // The items of a list may stand below their key without indentation.
            let list_below = (self.lines.get(self.next))
                .is_some_and(|l| l.indent == indent && list_item(l.text).is_some());
            let least = if list_below { indent } else { indent + 1 };
            let value = self.value(line.number, value, least, depth)?;
            entries.push((key.to_owned(), value));
        }
        Ok(Value::Map(entries))
    }

    fn list(&mut self, indent: usize, depth: usize) -> std::result::Result<Value, Failure> {
        let mut items = Vec::new();
        while let Some(line) = self.lines.get(self.next).filter(|l| l.indent == indent) {
            let Some(item) = list_item(line.text) else {
                break;
            };
            let number = line.number;
            if list_item(item).is_some() {
                // A list that begins behind the dash: go on as if it stood there
                // in a line of its own.
                let indent = indent + line.text.len() - item.len();
                self.lines[self.next] = Line {
                    number,
                    indent,
                    text: item,
                };
                items.push(self.block(indent, depth + 1)?);
                continue;
            }
            self.next += 1;
            items.push(self.value(number, item, indent + 1, depth)?);
        }
        Ok(Value::List(items))
    }

    /// The value written after a key or a dash, or in the lines below if there
    /// is nothing and they are indented by at least `least`.
    fn value(
        &mut self,
        number: usize,
        text: &str,
        least: usize,
        depth: usize,
    ) -> std::result::Result<Value, Failure> {
        // A tag such as `!!opencv-matrix` says nothing we need.
        let text = if text.starts_with('!') {
            text.split_once(' ').map_or("", |(_, rest)| rest.trim())
        } else {
            text
        };
        if text.starts_with('[') {
            return self.brackets(number, text, depth);
        }
        match self.lines.get(self.next) {
            Some(line) if text.is_empty() && line.indent >= least => {
                self.block(line.indent, depth + 1)
            }
            _ => Ok(Value::Text(unquote(text).to_owned())),
        }
    }

    /// A list in brackets that starts with `text` and may go on in the lines
    /// that follow.
    fn brackets(
        &mut self,
        number: usize,
        text: &str,
        depth: usize,
    ) -> std::result::Result<Value, Failure> {
        // The lists that are open, from the outside to the inside.
        let mut open: Vec<Vec<Value>> = Vec::new();
        let mut text = text;
        let mut number = number;
        // Whether a value has ended and only `,` or `]` may follow.
        let mut complete = false;
        loop {
            let mut rest = text;
            while let Some(c) = rest.chars().next() {
                match c {
                    c if c.is_whitespace() => rest = rest.trim_start(),
                    '[' if !complete => {
                        if depth + open.len() > MAX_DEPTH {
                            return Err((number, "nested too deeply".into()));
                        }
                        open.push(Vec::new());
                        rest = &rest[1..];
                    }
                    ',' if complete => {
                        complete = false;
                        rest = &rest[1..];
                    }
                    // Also after a comma: YAML allows one at the end.
                    ']' => {
                        rest = &rest[1..];
                        let done = Value::List(open.pop().unwrap_or_default());
                        match open.last_mut() {
                            Some(outer) => outer.push(done),
                            None if rest.trim().is_empty() => return Ok(done),
                            None => {
                                return Err((number, format!("{:?} after the list", rest.trim())));
                            }
                        }
                        complete = true;
                    }
                    ',' | '[' => return Err((number, format!("unexpected {c:?} in a list"))),
                    _ if complete => return Err((number, "no comma between two values".into())),
                    _ => {
                        let end = rest.find([',', ']', '[']).unwrap_or(rest.len());
                        if let Some(list) = open.last_mut() {
                            list.push(Value::Text(unquote(rest[..end].trim()).to_owned()));
                        }
                        complete = true;
                        rest = &rest[end..];
                    }
                }
            }
            let Some(line) = self.lines.get(self.next) else {
                return Err((number, "the list is not closed".into()));
            };
            self.next += 1;
            (text, number) = (line.text, line.number);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Value {
        Value::Text(s.into())
    }

    fn list(items: &[&str]) -> Value {
        Value::List(items.iter().map(|s| text(s)).collect())
    }

    fn map(entries: &[(&str, Value)]) -> Value {
        Value::Map(
            entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        )
    }

    /// The expected value is what PyYAML makes of the same text, except that
    /// numbers stay strings here.
    #[test]
    fn nested_mappings_and_lists() {
        let parsed = parse(concat!(
            "%YAML:1.0\n",
            "---\n",
            "# a comment\n",
            "name: \"a: b # c\"  # another\n",
            "note: it's 5 o'clock # third\n",
            "empty:\n",
            "matrix: !!opencv-matrix\n",
            "   rows: 2\n",
            "   data: [1, 2.5,   # end of row\n",
            "          -3e-1, 4,]\n",
            "rows:\n",
            "- [1, 2]\n",
            "- [3, 4]\n",
            "nested: [[a, b], [c]]\n",
            "below:\n",
            "  [x,\n",
            "   y]\n",
            "deep:\n",
            "  er:\n",
            "    - 7\n",
            "    - 'q'\n",
            "columns:\n",
            "- - 1\n",
            "  - -2\n",
            "- -   - 3\n",
            "      - 4\n",
            "last: /cam0/image\n",
        ));
        let expected = map(&[
            ("name", text("a: b # c")),
            ("note", text("it's 5 o'clock")),
            ("empty", text("")),
            (
                "matrix",
                map(&[
                    ("rows", text("2")),
                    ("data", list(&["1", "2.5", "-3e-1", "4"])),
                ]),
            ),
            (
                "rows",
                Value::List(vec![list(&["1", "2"]), list(&["3", "4"])]),
            ),
            ("nested", Value::List(vec![list(&["a", "b"]), list(&["c"])])),
            ("below", list(&["x", "y"])),
            ("deep", map(&[("er", list(&["7", "q"]))])),
            (
                "columns",
                Value::List(vec![
                    list(&["1", "-2"]),
                    Value::List(vec![list(&["3", "4"])]),
                ]),
            ),
            ("last", text("/cam0/image")),
        ]);
        assert_eq!(parsed, Ok(expected));
    }

    #[test]
    fn damaged_text_names_the_line() {
        for (text, line) in [
            ("a: 1\nb: [1, 2\n", 2),
            ("a: 1\nb: [1, 2\nc: 3\n", 3),
            ("a: 1\n[1, 2]\n", 2),
            ("a: [1, 2] 3\n", 1),
            ("a: [1,, 2]\n", 1),
            ("a: [1 [2]]\n", 1),
            ("a: 1\n  b: 2\n", 2),
            ("a: 1\n\tb: 2\n", 2),
            ("a: 1\na: 2\n", 2),
            ("just words\n", 1),
        ] {
            let (at, why) = parse(text).expect_err(text);
            assert_eq!(at, line, "{text:?}: {why}");
        }
    }

    #[test]
    fn deep_nesting_is_an_error_and_not_a_stack_overflow() {
        assert!(parse(&format!("a: {}", "[".repeat(1_000_000))).is_err());
        assert!(parse(&"[".repeat(1_000_000)).is_err());
        let staircase: String = (0..3000).map(|i| " ".repeat(i) + "a:\n").collect();
        assert!(parse(&staircase).is_err());
        assert!(parse(&"- ".repeat(100_000)).is_err());
    }
}
