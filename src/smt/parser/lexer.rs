//! The tokens of SMT-LIB 2.6 concrete syntax.

use super::{ErrorKind, ParseError, Position};

/// A token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Token {
    LParen,
    RParen,
    /// A numeral: one or more decimal digits.
    Numeral(String),
    /// A decimal `digits.digits`.
    Decimal(String),
    /// `#x...` or `#b...`: the literal as written.
    BitVector(String),
    /// A string literal, unescaped.
    Str(String),
    /// A symbol: its name (without the bars if it was quoted) and whether
    /// it was quoted. A quoted symbol is never a reserved word.
    Symbol {
        name: String,
        quoted: bool,
    },
    /// A keyword, with its leading `:`.
    Keyword(String),
}

impl Token {
    /// A short description, for error messages.
    pub(super) fn describe(&self) -> String {
        match self {
            Self::LParen => "`(`".into(),
            Self::RParen => "`)`".into(),
            Self::Numeral(s) | Self::Decimal(s) | Self::BitVector(s) => format!("`{s}`"),
            Self::Str(_) => "a string".into(),
            Self::Symbol {
                name,
                quoted: false,
            } => format!("`{name}`"),
            Self::Symbol { name, quoted: true } => format!("`|{name}|`"),
            Self::Keyword(k) => format!("`{k}`"),
        }
    }
}

/// A token, where it starts, and the byte range of its source text.
#[derive(Debug, Clone)]
pub(super) struct Spanned {
    pub(super) token: Token,
    pub(super) position: Position,
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Whether `c` may appear in a simple symbol (or a keyword, after the `:`).
pub(crate) fn is_symbol_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || "~!@$%^&*_-+=<>.?/".contains(c)
}

/// Splits source text into tokens.
pub(super) struct Lexer<'s> {
    src: &'s str,
    /// The byte offset of the next character.
    offset: usize,
    /// The position of the next character.
    position: Position,
}

impl<'s> Lexer<'s> {
    pub(super) fn new(src: &'s str) -> Self {
        Self {
            src,
            offset: 0,
            position: Position { line: 1, column: 1 },
        }
    }

    pub(super) fn source(&self) -> &'s str {
        self.src
    }

    /// The position of the next character.
    pub(super) fn position(&self) -> Position {
        self.position
    }

    fn peek_char(&self) -> Option<char> {
        self.src.get(self.offset..).and_then(|s| s.chars().next())
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek_char()?;
        self.offset += c.len_utf8();
        if c == '\n' {
            self.position.line = self.position.line.saturating_add(1);
            self.position.column = 1;
        } else {
            self.position.column = self.position.column.saturating_add(1);
        }
        Some(c)
    }

    /// Consume characters while `pred` holds, returning them.
    fn take_while(&mut self, pred: impl Fn(char) -> bool) -> &'s str {
        let start = self.offset;
        while self.peek_char().is_some_and(&pred) {
            self.bump();
        }
        self.src.get(start..self.offset).unwrap_or("")
    }

    /// Skip whitespace and comments.
    fn skip_trivia(&mut self) {
        loop {
            match self.peek_char() {
                Some(c) if c.is_whitespace() => {
                    self.bump();
                }
                Some(';') => {
                    self.take_while(|c| c != '\n');
                }
                _ => return,
            }
        }
    }

    /// The next token, or `None` at the end of the input.
    pub(super) fn next_token(&mut self) -> Result<Option<Spanned>, ParseError> {
        self.skip_trivia();
        let position = self.position;
        let start = self.offset;
        let Some(c) = self.bump() else {
            return Ok(None);
        };
        let error = |kind| ParseError { position, kind };
        let token = match c {
            '(' => Token::LParen,
            ')' => Token::RParen,
            '0'..='9' => {
                let rest = self.take_while(|c| c.is_ascii_digit());
                let mut text = format!("{c}{rest}");
                if self.peek_char() == Some('.') {
                    self.bump();
                    let fraction = self.take_while(|c| c.is_ascii_digit());
                    if fraction.is_empty() {
                        return Err(error(ErrorKind::InvalidLiteral(format!("{text}."))));
                    }
                    text.push('.');
                    text.push_str(fraction);
                    Token::Decimal(text)
                } else {
                    Token::Numeral(text)
                }
            }
            '#' => {
                let digits = self.take_while(|c| c.is_ascii_alphanumeric());
                Token::BitVector(format!("#{digits}"))
            }
            '"' => {
                let mut text = String::new();
                loop {
                    match self.bump() {
                        None => return Err(error(ErrorKind::UnterminatedString)),
                        // `""` is an escaped quote.
                        Some('"') if self.peek_char() == Some('"') => {
                            self.bump();
                            text.push('"');
                        }
                        Some('"') => break,
                        Some(c) => text.push(c),
                    }
                }
                Token::Str(text)
            }
            '|' => {
                let name = self.take_while(|c| c != '|').to_string();
                if self.bump().is_none() {
                    return Err(error(ErrorKind::UnterminatedSymbol));
                }
                Token::Symbol { name, quoted: true }
            }
            ':' => {
                let name = self.take_while(is_symbol_char);
                if name.is_empty() {
                    return Err(error(ErrorKind::InvalidCharacter(':')));
                }
                Token::Keyword(format!(":{name}"))
            }
            c if is_symbol_char(c) => {
                let rest = self.take_while(is_symbol_char);
                Token::Symbol {
                    name: format!("{c}{rest}"),
                    quoted: false,
                }
            }
            c => return Err(error(ErrorKind::InvalidCharacter(c))),
        };
        Ok(Some(Spanned {
            token,
            position,
            start,
            end: self.offset,
        }))
    }
}
