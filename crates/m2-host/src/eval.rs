//! Portable mini-evaluator for Squirrel 2.2.4 expressions (`eval`, `evalstring`, `execstring`,
//! `compilestring`).
//!
//! Primarily handles `@ ...` dynamic expressions embedded in `config/init.psb` (such as
//! `("isSteamOS" in ::getroottable() && isSteamOS()) ? {arcname="proton/sound",mntpath="sound"} : ...`)
//! and any small runtime expressions evaluated by game scripts without pulling in a full C++ compiler.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use m2_squirrel::{NativeClosure, SqString, Table, Value, Vm, VmError};

/// Registers `eval`, `evalstring`, `execstring`, `compilestring`, and `template` in `vm`.
pub fn register_eval_builtins(vm: &mut Vm) {
    vm.register_fn("eval", |vm, args| {
        let src = args.str(vm, 0)?.to_owned();
        let env = args
            .get(vm, 1)
            .cloned()
            .or_else(|| Some(args.this(vm).clone()));
        eval_squirrel_expr_native(vm, &src, env)
    });
    vm.register_fn("evalstring", |vm, args| {
        let src = args.str(vm, 0)?.to_owned();
        let env = args
            .get(vm, 1)
            .cloned()
            .or_else(|| Some(args.this(vm).clone()));
        eval_squirrel_expr_native(vm, &src, env)
    });
    vm.register_fn("execstring", |vm, args| {
        let src = args.str(vm, 0)?.to_owned();
        let env = args
            .get(vm, 1)
            .cloned()
            .or_else(|| Some(args.this(vm).clone()));
        eval_squirrel_expr_native(vm, &src, env)
    });
    vm.register_fn("compilestring", |vm, args| {
        let src = args.str(vm, 0)?.to_owned();
        let nc = NativeClosure::new(
            "compiled_expr",
            Rc::new(move |vm: &mut Vm, call_args| {
                let env = Some(call_args.this(vm).clone());
                eval_squirrel_expr_native(vm, &src, env)
            }),
        );
        Ok(Value::NativeClosure(nc))
    });
    vm.register_fn("template", |vm, args| {
        let src = args.str(vm, 0)?.to_owned();
        let env = args.get(vm, 1).cloned();
        eval_template(vm, &src, env)
    });
}

/// Evaluates a Squirrel expression or small statement sequence against `vm` (with optional `this` env).
pub fn eval_squirrel_expr(vm: &mut Vm, src: &str, env: Option<Value>) -> Result<Value, VmError> {
    let tokens = tokenize(src)?;
    eval_tokens(vm, &tokens, env, HashMap::new(), false)
}

fn eval_squirrel_expr_native(vm: &mut Vm, src: &str, env: Option<Value>) -> Result<Value, VmError> {
    let tokens = tokenize(src)?;
    eval_tokens(vm, &tokens, env, HashMap::new(), true)
}

fn eval_tokens(
    vm: &mut Vm,
    tokens: &[Tok],
    env: Option<Value>,
    locals: HashMap<String, Value>,
    allow_tail_defer: bool,
) -> Result<Value, VmError> {
    let env_val = env
        .map(|v| v.real_val())
        .filter(|v| !matches!(v, Value::Null))
        .unwrap_or_else(|| Value::Table(vm.root_table()));
    let mut parser = ExprParser {
        vm,
        env: env_val,
        locals,
        tokens,
        pos: 0,
        returned: None,
        allow_tail_defer,
        tail_call_allowed: false,
    };
    let mut last = Value::Null;
    while !parser.at_eof() && parser.returned.is_none() {
        while parser.eat(&Tok::Semi) {}
        if parser.at_eof() {
            break;
        }
        last = parser.parse_stmt()?;
        while parser.eat(&Tok::Semi) {}
    }
    Ok(parser.returned.unwrap_or(last))
}

fn eval_template(vm: &mut Vm, src: &str, env: Option<Value>) -> Result<Value, VmError> {
    // Handles `<?= expr ?>` substitutions if used.
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(start) = rest.find("<?=") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 3..];
        let Some(end) = after.find("?>") else {
            out.push_str(&rest[start..]);
            return Ok(Value::String(SqString::from_string(out)));
        };
        let expr = &after[..end];
        let val = eval_squirrel_expr(vm, expr, env.clone())?;
        out.push_str(&vm.value_to_string(&val)?);
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    Ok(Value::String(SqString::from_string(out)))
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(i32),
    Float(f32),
    Str(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Dot,
    Ellipsis,
    Comma,
    Colon,
    ColonColon,
    Semi,
    Question,
    Assign,
    NewSlot,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    BitAnd,
    BitOr,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, VmError> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `//`
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // Varargs `...`
        if b == b'.' && bytes.get(i + 1) == Some(&b'.') && bytes.get(i + 2) == Some(&b'.') {
            out.push(Tok::Ellipsis);
            i += 3;
            continue;
        }
        // String literal `"..."` or `'...'`
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            let mut s = String::new();
            while i < bytes.len() && bytes[i] != quote {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    match bytes[i] {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        b'\'' => s.push('\''),
                        other => s.push(other as char),
                    }
                    i += 1;
                } else {
                    let ch = src[i..].chars().next().unwrap_or('\0');
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if i >= bytes.len() {
                return Err(VmError::runtime("eval: unterminated string literal"));
            }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }
        // Number literal
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && matches!(bytes.get(i + 1), Some(b'x' | b'X')) {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let val = i64::from_str_radix(&src[start + 2..i], 16)
                    .map_err(|_| VmError::runtime("eval: invalid hex integer"))?;
                out.push(Tok::Int(val as i32));
                continue;
            }
            let mut is_float = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if bytes.get(i) == Some(&b'.') && bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let raw = &src[start..i];
            if is_float {
                let f: f32 = raw
                    .parse()
                    .map_err(|_| VmError::runtime("eval: invalid float"))?;
                out.push(Tok::Float(f));
            } else {
                let n: i64 = raw
                    .parse()
                    .map_err(|_| VmError::runtime("eval: invalid integer"))?;
                out.push(Tok::Int(n as i32));
            }
            continue;
        }
        // Identifier
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_owned()));
            continue;
        }
        // Two-char operators
        let next = bytes.get(i + 1).copied();
        match (b, next) {
            (b':', Some(b':')) => {
                out.push(Tok::ColonColon);
                i += 2;
            }
            (b'<', Some(b'-')) => {
                out.push(Tok::NewSlot);
                i += 2;
            }
            (b'=', Some(b'=')) => {
                out.push(Tok::Eq);
                i += 2;
            }
            (b'!', Some(b'=')) => {
                out.push(Tok::Ne);
                i += 2;
            }
            (b'<', Some(b'=')) => {
                out.push(Tok::Le);
                i += 2;
            }
            (b'>', Some(b'=')) => {
                out.push(Tok::Ge);
                i += 2;
            }
            (b'&', Some(b'&')) => {
                out.push(Tok::And);
                i += 2;
            }
            (b'|', Some(b'|')) => {
                out.push(Tok::Or);
                i += 2;
            }
            (b'(', _) => {
                out.push(Tok::LParen);
                i += 1;
            }
            (b')', _) => {
                out.push(Tok::RParen);
                i += 1;
            }
            (b'{', _) => {
                out.push(Tok::LBrace);
                i += 1;
            }
            (b'}', _) => {
                out.push(Tok::RBrace);
                i += 1;
            }
            (b'[', _) => {
                out.push(Tok::LBracket);
                i += 1;
            }
            (b']', _) => {
                out.push(Tok::RBracket);
                i += 1;
            }
            (b'.', _) => {
                out.push(Tok::Dot);
                i += 1;
            }
            (b',', _) => {
                out.push(Tok::Comma);
                i += 1;
            }
            (b':', _) => {
                out.push(Tok::Colon);
                i += 1;
            }
            (b';', _) => {
                out.push(Tok::Semi);
                i += 1;
            }
            (b'?', _) => {
                out.push(Tok::Question);
                i += 1;
            }
            (b'=', _) => {
                out.push(Tok::Assign);
                i += 1;
            }
            (b'<', _) => {
                out.push(Tok::Lt);
                i += 1;
            }
            (b'>', _) => {
                out.push(Tok::Gt);
                i += 1;
            }
            (b'!', _) => {
                out.push(Tok::Not);
                i += 1;
            }
            (b'+', _) => {
                out.push(Tok::Plus);
                i += 1;
            }
            (b'-', _) => {
                out.push(Tok::Minus);
                i += 1;
            }
            (b'*', _) => {
                out.push(Tok::Star);
                i += 1;
            }
            (b'/', _) => {
                out.push(Tok::Slash);
                i += 1;
            }
            (b'%', _) => {
                out.push(Tok::Percent);
                i += 1;
            }
            (b'&', _) => {
                out.push(Tok::BitAnd);
                i += 1;
            }
            (b'|', _) => {
                out.push(Tok::BitOr);
                i += 1;
            }
            _ => {
                return Err(VmError::runtime(format!(
                    "eval: unexpected character '{}' in expression",
                    b as char
                )));
            }
        }
    }
    Ok(out)
}

struct ExprParser<'a> {
    vm: &'a mut Vm,
    env: Value,
    locals: HashMap<String, Value>,
    tokens: &'a [Tok],
    pos: usize,
    returned: Option<Value>,
    allow_tail_defer: bool,
    tail_call_allowed: bool,
}

impl<'a> ExprParser<'a> {
    fn at_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn eat(&mut self, tok: &Tok) -> bool {
        if self.peek() == Some(tok) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_ident(&mut self, name: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == name) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, tok: &Tok) -> Result<(), VmError> {
        if self.eat(tok) {
            Ok(())
        } else {
            Err(VmError::runtime(format!(
                "eval: expected {tok:?}, got {:?}",
                self.peek()
            )))
        }
    }

    /// Returns `true` when the current `{` begins a table literal (`{ k = v, ... }`, `{ "k": v }`,
    /// `{ [k] = v }`, or `{}`) rather than a statement block (`{ stmt1; stmt2; }`).
    fn looks_like_table_literal(&self) -> bool {
        if self.peek() != Some(&Tok::LBrace) {
            return false;
        }
        match self.tokens.get(self.pos + 1) {
            Some(Tok::RBrace | Tok::Str(_) | Tok::LBracket) => return true,
            Some(Tok::Ident(_)) if matches!(self.tokens.get(self.pos + 2), Some(Tok::Colon)) => {
                return true;
            }
            _ => {}
        }
        // Scan at brace/paren/bracket depth 0 for a top-level `,` before `}` (which only occurs
        // in table literals, never in statement blocks).
        let mut depth = 0usize;
        let mut i = self.pos + 1;
        while let Some(tok) = self.tokens.get(i) {
            match tok {
                Tok::LParen | Tok::LBrace | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                Tok::RBrace => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                Tok::Comma if depth == 0 => return true,
                Tok::Semi if depth == 0 => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn parse_block_or_stmt(&mut self) -> Result<Value, VmError> {
        if self.eat(&Tok::LBrace) {
            let mut last = Value::Null;
            while !self.eat(&Tok::RBrace) && !self.at_eof() && self.returned.is_none() {
                while self.eat(&Tok::Semi) {}
                if self.eat(&Tok::RBrace) {
                    break;
                }
                last = self.parse_stmt()?;
                while self.eat(&Tok::Semi) {}
            }
            return Ok(last);
        }
        self.parse_stmt()
    }

    fn parse_stmt(&mut self) -> Result<Value, VmError> {
        if self.peek() == Some(&Tok::LBrace) && !self.looks_like_table_literal() {
            return self.parse_block_or_stmt();
        }
        if self.eat_ident("local") {
            let name = match self.peek().cloned() {
                Some(Tok::Ident(s)) => {
                    self.pos += 1;
                    s
                }
                other => {
                    return Err(VmError::runtime(format!(
                        "eval: expected variable name after 'local', got {other:?}"
                    )));
                }
            };
            let val = if self.eat(&Tok::Assign) {
                self.parse_expr()?
            } else {
                Value::Null
            };
            self.locals.insert(name, val.clone());
            return Ok(val);
        }
        if self.eat_ident("return") {
            let val = if matches!(self.peek(), None | Some(Tok::Semi | Tok::RBrace)) {
                Value::Null
            } else {
                self.tail_call_allowed = self.allow_tail_defer;
                let res = self.parse_stmt_or_expr();
                self.tail_call_allowed = false;
                res?
            };
            self.returned = Some(val.clone());
            return Ok(val);
        }
        if self.eat_ident("if") {
            self.expect(&Tok::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&Tok::RParen)?;
            if cond.is_truthy() {
                let res = self.parse_block_or_stmt()?;
                if self.eat_ident("else") {
                    self.skip_stmt()?;
                }
                return Ok(res);
            }
            self.skip_stmt()?;
            if self.eat_ident("else") {
                return self.parse_block_or_stmt();
            }
            return Ok(Value::Null);
        }
        self.tail_call_allowed = self.allow_tail_defer;
        let res = self.parse_stmt_or_expr();
        self.tail_call_allowed = false;
        res
    }

    fn skip_stmt(&mut self) -> Result<(), VmError> {
        if self.eat(&Tok::LBrace) {
            let mut depth = 1usize;
            while let Some(tok) = self.peek() {
                match tok {
                    Tok::LBrace => depth += 1,
                    Tok::RBrace => {
                        depth -= 1;
                        self.pos += 1;
                        if depth == 0 {
                            return Ok(());
                        }
                        continue;
                    }
                    _ => {}
                }
                self.pos += 1;
            }
            return Ok(());
        }
        self.skip_expr()?;
        let _ = self.eat(&Tok::Semi);
        Ok(())
    }

    /// Parses a statement that may begin with a global newslot (`::x <- expr`), local/field
    /// assignment (`x = expr`, `obj.field = expr`, `obj[idx] = expr`), or a plain expression.
    fn parse_stmt_or_expr(&mut self) -> Result<Value, VmError> {
        let save = self.pos;
        // Pattern 1: `::name <- expr` or `::name = expr`
        if self.eat(&Tok::ColonColon) {
            if let Some(Tok::Ident(name)) = self.peek().cloned() {
                self.pos += 1;
                if self.eat(&Tok::NewSlot) || self.eat(&Tok::Assign) {
                    self.tail_call_allowed = false;
                    let val = self.parse_expr()?;
                    self.vm.set_global(&name, val.clone());
                    return Ok(val);
                }
            }
            self.pos = save;
        }
        // Pattern 2: `name = expr` or `name <- expr`
        if let Some(Tok::Ident(name)) = self.peek().cloned() {
            let next = self.tokens.get(self.pos + 1);
            if matches!(next, Some(Tok::Assign | Tok::NewSlot)) {
                let is_newslot = matches!(next, Some(Tok::NewSlot));
                self.pos += 2;
                self.tail_call_allowed = false;
                let val = self.parse_expr()?;
                if is_newslot {
                    let key = Value::string(&name);
                    if self.vm.raw_set(&self.env, key, val.clone()).is_err() {
                        self.vm.set_global(&name, val.clone());
                    }
                } else if let Some(slot) = self.locals.get_mut(&name) {
                    *slot = val.clone();
                } else {
                    let key = Value::string(&name);
                    if self.vm.set_slot(&self.env, &key, val.clone()).is_err() {
                        self.vm.set_global(&name, val.clone());
                    }
                }
                return Ok(val);
            }
        }
        // Pattern 3: `lhs.field = expr` or `lhs[idx] = expr`
        self.parse_assign_or_expr()
    }

    fn parse_assign_or_expr(&mut self) -> Result<Value, VmError> {
        // Parse postfix chain while tracking the last `(container, key)` for possible `=` / `<-`.
        let save = self.pos;
        let saved_tail = self.tail_call_allowed;
        self.tail_call_allowed = false;
        if let Ok((mut cur, _)) = self.parse_primary() {
            let mut last_target: Option<(Value, Value)> = None;
            loop {
                if self.eat(&Tok::Dot) {
                    if let Some(Tok::Ident(name)) = self.peek().cloned() {
                        self.pos += 1;
                        let key = Value::string(&name);
                        if matches!(self.peek(), Some(Tok::Assign | Tok::NewSlot)) {
                            last_target = Some((cur, key));
                            break;
                        }
                        if let Ok(next) = self.lookup_slot(&cur, &key) {
                            cur = next;
                            continue;
                        }
                    }
                    break;
                } else if self.eat(&Tok::LBracket) {
                    if let Ok(idx) = self.parse_expr() {
                        if self.eat(&Tok::RBracket) {
                            if matches!(self.peek(), Some(Tok::Assign | Tok::NewSlot)) {
                                last_target = Some((cur, idx));
                                break;
                            }
                            if let Ok(next) = self.lookup_slot(&cur, &idx) {
                                cur = next;
                                continue;
                            }
                        }
                    }
                    break;
                } else {
                    break;
                }
            }
            if let Some((target, key)) = last_target {
                let is_newslot = self.eat(&Tok::NewSlot);
                if !is_newslot {
                    self.expect(&Tok::Assign)?;
                }
                let val = self.parse_expr()?;
                if is_newslot {
                    self.vm.raw_set(&target, key, val.clone())?;
                } else {
                    self.vm.set_slot(&target, &key, val.clone())?;
                }
                return Ok(val);
            }
        }
        self.pos = save;
        self.tail_call_allowed = saved_tail;
        self.parse_expr()
    }

    fn parse_expr(&mut self) -> Result<Value, VmError> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Value, VmError> {
        let cond = self.parse_or()?;
        if self.eat(&Tok::Question) {
            if cond.is_truthy() {
                let then_val = self.parse_expr()?;
                self.expect(&Tok::Colon)?;
                self.skip_expr()?;
                Ok(then_val)
            } else {
                self.skip_expr()?;
                self.expect(&Tok::Colon)?;
                self.parse_expr()
            }
        } else {
            Ok(cond)
        }
    }

    /// Skips an unevaluated branch (e.g., dead side of `?:`, `&&`, `||`) respecting nesting.
    fn skip_expr(&mut self) -> Result<(), VmError> {
        let mut depth = 0usize;
        while let Some(tok) = self.peek() {
            match tok {
                Tok::LParen | Tok::LBrace | Tok::LBracket => {
                    depth += 1;
                    self.pos += 1;
                }
                Tok::RParen | Tok::RBrace | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    self.pos += 1;
                }
                Tok::Colon | Tok::Semi | Tok::Comma if depth == 0 => break,
                _ => {
                    self.pos += 1;
                }
            }
        }
        Ok(())
    }

    fn parse_or(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_and()?;
        while self.eat(&Tok::Or) {
            if lhs.is_truthy() {
                self.skip_expr()?;
            } else {
                lhs = self.parse_and()?;
            }
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_bitor()?;
        while self.eat(&Tok::And) {
            if lhs.is_false() {
                self.skip_expr()?;
            } else {
                lhs = self.parse_bitor()?;
            }
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&Tok::BitOr) {
            let rhs = self.parse_bitand()?;
            let a = lhs.to_numeric_i32().unwrap_or(0);
            let b = rhs.to_numeric_i32().unwrap_or(0);
            lhs = Value::Int(a | b);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_eq()?;
        while self.eat(&Tok::BitAnd) {
            let rhs = self.parse_eq()?;
            let a = lhs.to_numeric_i32().unwrap_or(0);
            let b = rhs.to_numeric_i32().unwrap_or(0);
            lhs = Value::Int(a & b);
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_rel()?;
        loop {
            if self.eat(&Tok::Eq) {
                let rhs = self.parse_rel()?;
                lhs = Value::Bool(lhs.sq_eq(&rhs));
            } else if self.eat(&Tok::Ne) {
                let rhs = self.parse_rel()?;
                lhs = Value::Bool(!lhs.sq_eq(&rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_add()?;
        loop {
            if self.eat_ident("in") {
                let container = self.parse_add()?;
                let exists = self.vm.slot_exists(&container, &lhs)?;
                lhs = Value::Bool(exists);
            } else if self.eat(&Tok::Lt) {
                let rhs = self.parse_add()?;
                lhs = Value::Bool(self.vm.compare_values(&lhs, &rhs)? < 0);
            } else if self.eat(&Tok::Le) {
                let rhs = self.parse_add()?;
                lhs = Value::Bool(self.vm.compare_values(&lhs, &rhs)? <= 0);
            } else if self.eat(&Tok::Gt) {
                let rhs = self.parse_add()?;
                lhs = Value::Bool(self.vm.compare_values(&lhs, &rhs)? > 0);
            } else if self.eat(&Tok::Ge) {
                let rhs = self.parse_add()?;
                lhs = Value::Bool(self.vm.compare_values(&lhs, &rhs)? >= 0);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_mul()?;
        loop {
            if self.eat(&Tok::Plus) {
                let rhs = self.parse_mul()?;
                lhs = match (&lhs, &rhs) {
                    (Value::String(_), _) | (_, Value::String(_)) => {
                        let a = self.vm.value_to_string(&lhs)?;
                        let b = self.vm.value_to_string(&rhs)?;
                        Value::String(SqString::from_string(format!("{a}{b}")))
                    }
                    (Value::Int(a), Value::Int(b)) => Value::Int(a.wrapping_add(*b)),
                    _ => Value::Float(
                        lhs.to_numeric_f32().unwrap_or(0.0) + rhs.to_numeric_f32().unwrap_or(0.0),
                    ),
                };
            } else if self.eat(&Tok::Minus) {
                let rhs = self.parse_mul()?;
                lhs = match (&lhs, &rhs) {
                    (Value::Int(a), Value::Int(b)) => Value::Int(a.wrapping_sub(*b)),
                    _ => Value::Float(
                        lhs.to_numeric_f32().unwrap_or(0.0) - rhs.to_numeric_f32().unwrap_or(0.0),
                    ),
                };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Value, VmError> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat(&Tok::Star) {
                let rhs = self.parse_unary()?;
                lhs = match (&lhs, &rhs) {
                    (Value::Int(a), Value::Int(b)) => Value::Int(a.wrapping_mul(*b)),
                    _ => Value::Float(
                        lhs.to_numeric_f32().unwrap_or(0.0) * rhs.to_numeric_f32().unwrap_or(0.0),
                    ),
                };
            } else if self.eat(&Tok::Slash) {
                let rhs = self.parse_unary()?;
                lhs = match (&lhs, &rhs) {
                    (Value::Int(a), Value::Int(b)) if *b != 0 => Value::Int(a.wrapping_div(*b)),
                    _ => Value::Float(
                        lhs.to_numeric_f32().unwrap_or(0.0) / rhs.to_numeric_f32().unwrap_or(1.0),
                    ),
                };
            } else if self.eat(&Tok::Percent) {
                let rhs = self.parse_unary()?;
                let a = lhs.to_numeric_i32().unwrap_or(0);
                let b = rhs.to_numeric_i32().unwrap_or(1);
                lhs = Value::Int(if b == 0 { 0 } else { a.wrapping_rem(b) });
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Value, VmError> {
        if self.eat(&Tok::Not) {
            let v = self.parse_unary()?;
            return Ok(Value::Bool(v.is_false()));
        }
        if self.eat(&Tok::Minus) {
            let v = self.parse_unary()?;
            return Ok(match v {
                Value::Int(i) => Value::Int(i.wrapping_neg()),
                Value::Float(f) => Value::Float(-f),
                _ => Value::Int(0),
            });
        }
        if self.eat_ident("typeof") {
            let v = self.parse_unary()?;
            return self.vm.value_typeof(&v);
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Value, VmError> {
        let can_defer = self.tail_call_allowed;
        self.tail_call_allowed = false;
        let (mut cur, mut receiver) = self.parse_primary()?;
        loop {
            if self.eat(&Tok::Dot) {
                let name = match self.peek().cloned() {
                    Some(Tok::Ident(s)) => {
                        self.pos += 1;
                        s
                    }
                    other => {
                        return Err(VmError::runtime(format!(
                            "eval: expected field name after '.', got {other:?}"
                        )));
                    }
                };
                let next = self.lookup_slot(&cur, &Value::string(&name))?;
                receiver = cur;
                cur = next;
            } else if self.eat(&Tok::LBracket) {
                let idx = self.parse_expr()?;
                self.expect(&Tok::RBracket)?;
                let next = self.lookup_slot(&cur, &idx)?;
                receiver = cur;
                cur = next;
            } else if self.eat(&Tok::LParen) {
                let mut args = Vec::new();
                if !self.eat(&Tok::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                }
                let at_tail = can_defer
                    && self.tokens[self.pos..]
                        .iter()
                        .all(|t| matches!(t, Tok::Semi | Tok::RBrace));
                if at_tail {
                    self.vm.defer_call(cur, receiver, args);
                    self.returned = Some(Value::Null);
                    return Ok(Value::Null);
                }
                cur = self.vm.call_value(&cur, receiver.clone(), &args)?;
                receiver = self.env.clone();
            } else {
                break;
            }
        }
        Ok(cur)
    }

    fn parse_primary(&mut self) -> Result<(Value, Value), VmError> {
        if self.eat(&Tok::ColonColon) {
            let root = Value::Table(self.vm.root_table());
            let name = match self.peek().cloned() {
                Some(Tok::Ident(s)) => {
                    self.pos += 1;
                    s
                }
                other => {
                    return Err(VmError::runtime(format!(
                        "eval: expected identifier after '::', got {other:?}"
                    )));
                }
            };
            let val = self
                .vm
                .get_global(&name)
                .ok_or_else(|| VmError::runtime(format!("eval: global '{name}' not found")))?;
            return Ok((val, root));
        }

        match self.peek().cloned() {
            Some(Tok::Int(v)) => {
                self.pos += 1;
                Ok((Value::Int(v), self.env.clone()))
            }
            Some(Tok::Float(v)) => {
                self.pos += 1;
                Ok((Value::Float(v), self.env.clone()))
            }
            Some(Tok::Str(s)) => {
                self.pos += 1;
                Ok((Value::String(SqString::from_string(s)), self.env.clone()))
            }
            Some(Tok::Ident(name)) => {
                self.pos += 1;
                match name.as_str() {
                    "null" => Ok((Value::Null, self.env.clone())),
                    "true" => Ok((Value::Bool(true), self.env.clone())),
                    "false" => Ok((Value::Bool(false), self.env.clone())),
                    "this" => Ok((self.env.clone(), self.env.clone())),
                    "function" => {
                        let fn_name = if let Some(Tok::Ident(s)) = self.peek().cloned() {
                            self.pos += 1;
                            s
                        } else {
                            String::from("<anon>")
                        };
                        self.expect(&Tok::LParen)?;
                        let mut params: Vec<(String, Option<Arc<[Tok]>>)> = Vec::new();
                        let mut has_varargs = false;
                        if !self.eat(&Tok::RParen) {
                            loop {
                                if self.eat(&Tok::Ellipsis) {
                                    has_varargs = true;
                                    break;
                                } else if let Some(Tok::Ident(p)) = self.peek().cloned() {
                                    self.pos += 1;
                                    let default_toks = if self.eat(&Tok::Assign) {
                                        let start = self.pos;
                                        self.skip_expr()?;
                                        Some(Arc::<[Tok]>::from(&self.tokens[start..self.pos]))
                                    } else {
                                        None
                                    };
                                    params.push((p, default_toks));
                                } else {
                                    return Err(VmError::runtime(format!(
                                        "eval: expected parameter name or '...', got {:?}",
                                        self.peek()
                                    )));
                                }
                                if !self.eat(&Tok::Comma) {
                                    break;
                                }
                            }
                            self.expect(&Tok::RParen)?;
                        }
                        self.expect(&Tok::LBrace)?;
                        let body_start = self.pos;
                        let mut depth = 1usize;
                        while let Some(tok) = self.peek() {
                            match tok {
                                Tok::LBrace => depth += 1,
                                Tok::RBrace => {
                                    depth -= 1;
                                    if depth == 0 {
                                        break;
                                    }
                                }
                                _ => {}
                            }
                            self.pos += 1;
                        }
                        let body_toks: Arc<[Tok]> = Arc::from(&self.tokens[body_start..self.pos]);
                        self.expect(&Tok::RBrace)?;

                        // Captured locals are cloned once per closure invocation to isolate per-call scope.
                        let captured_locals = self.locals.clone();
                        let nc = NativeClosure::new(
                            fn_name.as_str(),
                            Rc::new(move |vm: &mut Vm, call_args| {
                                let call_env = call_args.this(vm).real_val();
                                let mut locals = captured_locals.clone();
                                for (idx, (pname, def_toks)) in params.iter().enumerate() {
                                    let v = if idx < call_args.len() {
                                        call_args.get_or_null(vm, idx).clone()
                                    } else if let Some(dt) = def_toks {
                                        eval_tokens(
                                            vm,
                                            dt,
                                            Some(call_env.clone()),
                                            locals.clone(),
                                            false,
                                        )?
                                    } else {
                                        Value::Null
                                    };
                                    locals.insert(pname.clone(), v);
                                }
                                if has_varargs {
                                    let var_start = params.len();
                                    let var_len = call_args.len().saturating_sub(var_start);
                                    let mut vargv = Vec::with_capacity(var_len);
                                    for idx in var_start..call_args.len() {
                                        vargv.push(call_args.get_or_null(vm, idx).clone());
                                    }
                                    locals.insert(
                                        String::from("vargv"),
                                        Value::Array(Rc::new(RefCell::new(vargv))),
                                    );
                                }
                                eval_tokens(vm, &body_toks, Some(call_env), locals, true)
                            }),
                        );
                        Ok((Value::NativeClosure(nc), self.env.clone()))
                    }
                    _ => {
                        if let Some(v) = self.locals.get(&name) {
                            return Ok((v.clone(), self.env.clone()));
                        }
                        let key = Value::string(&name);
                        if let Some(v) = self.vm.get_property(&self.env, &key)? {
                            return Ok((v, self.env.clone()));
                        }
                        if let Some(v) = self.vm.get_global(&name) {
                            return Ok((v, Value::Table(self.vm.root_table())));
                        }
                        Err(VmError::runtime(format!(
                            "eval: identifier '{name}' not found"
                        )))
                    }
                }
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let v = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok((v, self.env.clone()))
            }
            Some(Tok::LBrace) => {
                self.pos += 1;
                let tbl = Table::new_ref();
                while !self.eat(&Tok::RBrace) {
                    let key = match self.peek().cloned() {
                        Some(Tok::Ident(k)) => {
                            self.pos += 1;
                            Value::String(SqString::from_string(k))
                        }
                        Some(Tok::Str(k)) => {
                            self.pos += 1;
                            Value::String(SqString::from_string(k))
                        }
                        Some(Tok::LBracket) => {
                            self.pos += 1;
                            let k = self.parse_expr()?;
                            self.expect(&Tok::RBracket)?;
                            k
                        }
                        other => {
                            return Err(VmError::runtime(format!(
                                "eval: expected table key, got {other:?}"
                            )));
                        }
                    };
                    if !self.eat(&Tok::Assign) && !self.eat(&Tok::Colon) && !self.eat(&Tok::NewSlot)
                    {
                        return Err(VmError::runtime(
                            "eval: expected '=' or ':' in table literal",
                        ));
                    }
                    let val = self.parse_expr()?;
                    tbl.borrow_mut().new_slot(key, val)?;
                    let _ = self.eat(&Tok::Comma) || self.eat(&Tok::Semi);
                }
                Ok((Value::Table(tbl), self.env.clone()))
            }
            Some(Tok::LBracket) => {
                self.pos += 1;
                let mut items = Vec::new();
                while !self.eat(&Tok::RBracket) {
                    items.push(self.parse_expr()?);
                    let _ = self.eat(&Tok::Comma);
                }
                Ok((Value::Array(Rc::new(RefCell::new(items))), self.env.clone()))
            }
            other => Err(VmError::runtime(format!(
                "eval: unexpected token {other:?}"
            ))),
        }
    }

    fn lookup_slot(&mut self, obj: &Value, key: &Value) -> Result<Value, VmError> {
        if let Some(v) = self.vm.get_property(obj, key)? {
            return Ok(v);
        }
        Err(VmError::runtime(format!(
            "eval: index '{}' does not exist",
            key.default_to_string()
        )))
    }
}
