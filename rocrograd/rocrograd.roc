app [main!] {
	roclet: "https://github.com/ageron/roclet-display/releases/download/0.4.0/Gv78dUSQfYRU2yvV9HuS5oHYdMfik84S4sgsej6mbjLd.tar.zst",
}

import roclet.Display
import Graphviz

# %%
# # Rocrograd
#
# Basic Neural Networks in Roc
#
# Inspired by Andrej Karpathy's videos: <https://www.youtube.com/watch?v=VMj-3S1tku0>

# %%
# # Basic autodifferentiation example

# %%
net : Net
net =
	\\    x1 = 2
	\\    x2 = 0
	\\    w1 = -3
	\\    w2 = 1
	\\    b  = 6.8813735870195432
	\\
	\\    o  = tanh(x1*w1 + x2*w2 + b)

net_after = Net.backprop_from(net, "o")

out_svg = match Net.svg_of(net_after, "o") {
	Ok(svg) => Display.svg("Computation graph for o, after backprop", svg)
	Err(_) => Display.text("There is no node named o.")
}

# %%
# Goals
# 1) Make it pleasant to explore the design space of neural networks.
#   I am making a game and I have a feature in mind which depends on users training networks.
#   So I want a nice way to explore and share ideas for that. Roc made it easy to add a Domain Specific Language (see code above), which is much nicer than the plain Roc below, which has a state to pass around.
#   There's some bugs in the current implementation, but I'm not fixing them until I really understand what's wrong (Although it's cool that claude checked my work while getting this roclet integration together).
#
# 2) Learn the performance limits of networks written in pure roc vs with platform support, tensors, GPU, etc
#   I have not done any performance-aware programming on this yet.
#   I ran a small benchmark against Andrej Karpathy's micrograd and George Hotz's tinygrad, and rocrograd is very slow.
#   But once the design settles a bit, there will be a lot of improvements to explore.

# %%
# # The same neuron in plain Roc
#
# Built one node at a time with the `Net` API. Each call returns the new node and
# the updated network, and you choose every node's name yourself, as in the
# micrograd video.

# %%
roc_net : Net
roc_net = {
	var $net = Net.empty

	(x1, $net) = $net.new(2, "x1")
	(x2, $net) = $net.new(0, "x2")

	(w1, $net) = $net.new(-3, "w1")
	(w2, $net) = $net.new(1, "w2")

	(b, $net) = $net.new(6.8813735870195432, "b")

	(x1w1, $net) = $net.multiply(x1, w1, "x1*w1")
	(x2w2, $net) = $net.multiply(x2, w2, "x2*w2")
	(x1w1x2w2, $net) = $net.add(x1w1, x2w2, "x1*w1 + x2*w2")
	(n, $net) = $net.add(x1w1x2w2, b, "n")
	(_o, $net) = $net.tanh(n, "o")

	$net
}

# %%
# ## Backprop
# A single sweep from the output fills in every gradient: the derivative of the
# output with respect to each node.

# %%
roc_after = Net.backprop_from(roc_net, "o")

# %%
# ## The computation graph
# Every value is a box showing its data and gradient, and every operation is a
# circle. The layout is done in pure Roc by `Net.svg`.

# %%
out_roc_neuron = match Net.svg_of(roc_after, "o") {
	Ok(svg) => Display.svg("Computation graph for o in plain Roc, after backprop", svg)
	Err(_) => Display.text("There is no node named o.")
}

# %%
# # The network
#
# A general scalar backprop engine, based off of micrograd, Karpathy's pedagogy
# for "backpropagation without tensors". A `Net` is a dictionary of named values,
# and each value remembers how it was made.

# %%
Operation : [Plus, Minus, Times, DivBy]

Func : [Tanh]

ValueSource : [JustSet, FromOp(Operation, Str, Str), FromFunc(Func, Str)]

Value := { value : Dec, reference : Str, source : ValueSource, grad : Dec }.{
	is_eq = |first, second| first.reference == second.reference
}

defaultValue = |value, reference, source| {
	value,
	reference,
	source,
	grad: 0,
}

# %%
Net :: { values : Dict(Str, Value) }.{
	from_quote : Str -> Try(Net, [BadQuotedBytes(Str)])
	from_quote = |lit| {
		var $state = Net.empty
		var $line_no = 0.U64
		for raw_line in lit.split_on("\n") {
			$line_no = $line_no + 1
			code = match raw_line.split_first("#") {
				Ok({ before, after: _ }) => before.trim()
				Err(_) => raw_line.trim()
			}
			if !code.is_empty() {
				fail = |msg| Err(BadQuotedBytes("Net literal, line ${$line_no.to_str()}: ${msg}\n    ${raw_line.trim()}"))
				match Expr.parse_assignment(code) {
					Err(ParseError(msg)) => return fail(msg)
					Ok((name, expr)) =>
						match $state.define(name, expr) {
							Ok(new_state) => {
								$state = new_state
							}
							Err(msg) => return fail(msg)
						}
					}
			}
		}
		Ok($state)
	}

	# Add the node `name = expr`, plus a node for every sub-expression not already in the graph
	define : Net, Str, Expr -> Try(Net, Str)
	define = |state, name, expr|
		match state.get(name) {
			Ok(_) => Err("'${name}' is already defined")
			Err(_) =>
				match expr {
					Num(n) => Ok(state.new(n, name).1)
					Var(other) => Err("'${name} = ${other}' would just be an alias; use an expression instead")
					_ => state.eval(expr, name).map_ok(|(_value, new_state)| new_state)
				}
			}

	# Evaluate `expr` into a node named `name`. Children are named by their
	# canonical text (Expr.to_str), so shared sub-expressions are reused.
	eval : Net, Expr, Str -> Try((Value, Net), Str)
	eval = |state, expr, name|
		match expr {
			Num(n) => Ok(state.new(n, name))
			Var(ref) =>
				match state.get(ref) {
					Ok(value) => Ok((value, state))
					Err(_) => Err("'${ref}' is not defined (yet)")
				}
			BinOp(op, left, right) => {
				(left_value, state1) = state.eval_child(left)?
				(right_value, state2) = state1.eval_child(right)?
				Ok(op_helper(op)(state2, left_value, right_value, name))
			}
			Func(func, inner) => {
				(inner_value, state1) = state.eval_child(inner)?
				match func {
					Tanh => Ok(state1.tanh(inner_value, name))
				}
			}
		}

	eval_child : Net, Expr -> Try((Value, Net), Str)
	eval_child = |state, expr| {
		child_name = expr.to_str()
		match state.get(child_name) {
			# Already built (e.g. `a * b` used on two lines) — reuse it
			Ok(existing) => Ok((existing, state))
			Err(_) => state.eval(expr, child_name)
		}
	}

	# Dict like
	insert : Net, Str, Value -> Net
	insert = |state, key, value| Net.{ values: state.values.insert(key, value) }

	get : Net, Str -> Try(Value, [KeyNotFound])
	get = |state, key| state.values.get(key)

	empty : Net
	empty = Net.{ values: Dict.empty() }

	# Begin micrograd stuff
	new : Net, Dec, Str -> (Value, Net)
	new = |state, value, newId| {
		newValue = defaultValue(value, newId, JustSet)

		(newValue, state.insert(newId, newValue))
	}

	op_helper : Operation -> (Net, Value, Value, Str -> (Value, Net))
	op_helper = |operation|
		|state, first, second, newId| {

			newVal = match operation {
				Plus => first.value + second.value
				Minus => first.value - second.value
				Times => first.value * second.value
				DivBy => first.value / second.value
			}

			node = {
				value: newVal,
				reference: newId,
				source: FromOp(operation, first.reference, second.reference),
				grad: 0,
			}

			(node, state.insert(newId, node))
		}

	# Parents of child will have gradients set accordingly
	backPropogateFromChild : Net, Value -> (Net, Value)
	backPropogateFromChild = |state, child| {
		outputGradient = 1
		newChild = { ..child, grad: outputGradient }
		newState = state.insert(child.reference, newChild)
		(backPropogateHelper(newState, newChild), newChild)
	}

	backPropogateHelper : Net, Value -> Net
	backPropogateHelper = |state, child|
		match child.source {
			JustSet => state
			FromOp(op, firstRef, secondRef) => {
				match (state.get(firstRef), state.get(secondRef)) {
					(Ok(first), Ok(second)) => {
						newFirst = {
							..first,
							grad: match op {
								Times => first.grad + child.grad * second.value
								_ => first.grad + child.grad * 1.0
							},
						}
						var $newState = state.insert(firstRef, newFirst)
						$newState = backPropogateHelper($newState, newFirst)

						# Re-read the second parent from the updated state: it may be
						# the same node as the first (`j = g + g`), whose gradient
						# was just accumulated above.
						secondNow = match $newState.get(secondRef) {
							Ok(value) => value
							Err(_) => second
						}
						newSecond = {
							..secondNow,
							grad: match op {
								Times => secondNow.grad + child.grad * first.value
								_ => secondNow.grad + child.grad * 1.0
							},
						}
						$newState = $newState.insert(secondRef, newSecond)
						backPropogateHelper($newState, newSecond)
					}
					_ => state
				}
			}
			FromFunc(func, ref) => {
				match (state.get(ref)) {
					Ok(parent) => {
						newFirst = {
							..parent,
							grad: match func {
								Tanh => {
									e = Dec.e
									x = parent.value
									t = (e.pow(2 * x) - 1) / (e.pow(2 * x) + 1)

									parent.grad + (1 - t.pow(2)) * child.grad
								}
							},
						}
						var $newState = state.insert(ref, newFirst)
						backPropogateHelper($newState, newFirst)
					}
					_ => state
				}
			}
		}

	add : Net, Value, Value, Str -> (Value, Net)
	add = |state, first, second, newId| op_helper(Plus)(state, first, second, newId)

	subtractNodes : Net, Value, Value, Str -> (Value, Net)
	subtractNodes = |state, first, second, newId| op_helper(Minus)(state, first, second, newId)

	multiply : Net, Value, Value, Str -> (Value, Net)
	multiply = |state, first, second, newId| op_helper(Times)(state, first, second, newId)

	divide : Net, Value, Value, Str -> (Value, Net)
	divide = |state, first, second, newId| op_helper(DivBy)(state, first, second, newId)

	tanh : Net, Value, Str -> (Value, Net)
	tanh = |state, value, newId| {

		e = Dec.e
		x = value.value
		t = (e.pow(2 * x) - 1) / (e.pow(2 * x) + 1)

		node = {
			value: t,
			reference: newId,
			source: FromFunc(Tanh, value.reference),
			grad: 0,
		}

		(node, state.insert(newId, node))
	}

	iter : Net, Value -> List(Value)
	iter = |state, value| {
		process_parents = |parents|
			parents
				|> List.map(
					|ref| {
						match state.get(ref) {
							Err(KeyNotFound) => []
							Ok(new_val) => state.iter(new_val)
						}
					},
				)
				|> List.join
				|> List.append(value)

		match value.source {
			JustSet => [value]
			FromOp(_op, first, second) =>
				dedupe(process_parents([first, second]))
			FromFunc(_op, first) =>
				dedupe(process_parents([first]))
			}

	}

	# Deduplicate by reference. Values do not need a hash method: references
	# are strings and are already unique inside a Net graph.
	dedupe : List(Value) -> List(Value)
	dedupe = |values| {
		var $seen = Dict.empty()
		var $out = []
		for value in values {
			match $seen.get(value.reference) {
				Ok(_) => {}
				Err(_) => {
					$seen = $seen.insert(value.reference, {})
					$out = $out.append(value)
				}
			}
		}
		$out
	}

	# Public helpers. The implementation lives below; these methods are the
	# stable API exposed by the `Net` type.
	display : Net, Value -> Str
	display = |state, node| Graphviz.to_edotor_url(graph_top(state, node))

	# The same graph as a standalone SVG document, laid out in pure Roc.
	svg : Net, Value -> Str
	svg = |state, node| Graphviz.to_svg(graph_top(state, node))

	# The SVG for the node named `name`, if it exists.
	svg_of : Net, Str -> Try(Str, [KeyNotFound])
	svg_of = |state, name| state.get(name).map_ok(|node| Graphviz.to_svg(graph_top(state, node)))

	# DOT source for the graph ending at `node`.
	dot : Net, Value -> Str
	dot = |state, node| Graphviz.to_dot(graph_top(state, node))

	backprop_from : Net, Str -> Net
	backprop_from = |nodes, name| backprop_from_top(nodes, name)

	value_of : Net, Str -> Try(Dec, [KeyNotFound])
	value_of = |nodes, name| value_of_top(nodes, name)

	grad_of : Net, Str -> Try(Dec, [KeyNotFound])
	grad_of = |nodes, name| grad_of_top(nodes, name)

	close : Try(Dec, [KeyNotFound]), Dec -> Bool
	close = |actual, expected| close_top(actual, expected)

}

# %%
# Micrograd-style graph: each value is a `name | data | grad` record (stacked,
# which keeps long names from making the graph very wide), and each computed
# value gets a small circle for the operation that produced it.
graph_top : Net, Value -> Graphviz
graph_top = |state, node| {
	# iter returns the node plus every unique ancestor
	state.iter(node).fold(Graphviz.digraph_lr("G"), graph_helper_top)
}

graph_helper_top : Graphviz, Value -> Graphviz
graph_helper_top = |graph, node| {
	ref = node.reference
	withNode = Graphviz.node_shaped(graph, ref, "${record_escape(ref)} | data ${fmt4(node.value)} | grad ${fmt4(node.grad)}", "record")

	# References come from expression text, which never contains `#`
	# (from_quote strips comments), so this id cannot collide with a value.
	op_id = "${ref}#op"
	with_op = |g, symbol, parents|
		parents.fold(
			Graphviz.node_shaped(g, op_id, symbol, "circle") |> Graphviz.edge(op_id, ref),
			|acc, parent| Graphviz.edge(acc, parent, op_id),
		)

	match node.source {
		JustSet => withNode
		FromOp(op_used, first, second) => with_op(withNode, op_symbol(op_used), [first, second])
		FromFunc(func_used, first) =>
			match func_used {
				Tanh => with_op(withNode, "tanh", [first])
			}
		}
}

op_symbol : Operation -> Str
op_symbol = |op|
	match op {
		Plus => "+"
		Minus => "-"
		Times => "*"
		DivBy => "/"
	}

# DOT record labels treat these characters as structure.
record_escape : Str -> Str
record_escape = |s|
	["\\", "{", "}", "|", "<", ">"].fold(s, |acc, ch| acc.replace_each(ch, "\\${ch}"))

# A number with exactly four decimal places, rounded half away from zero,
# like micrograd's `%.4f`.
fmt4 : Dec -> Str
fmt4 = |x| {
	s = (x.abs() + 0.00005).to_str()
	(whole, frac) = match s.split_first(".") {
		Ok({ before, after }) => (before, after)
		Err(_) => (s, "")
	}
	digits = Str.from_utf8_lossy(Str.to_utf8(frac).take_first(4))
	padded = "${digits}${Str.repeat("0", 4 - Str.to_utf8(digits).len())}"
	sign = if x < 0 and !(whole == "0" and padded == "0000") "-" else ""
	"${sign}${whole}.${padded}"
}

# %%
# Implementations behind the public Net methods.
backprop_from_top : Net, Str -> Net
backprop_from_top = |nodes, name|
	match nodes.get(name) {
		Ok(out) => nodes.backPropogateFromChild(out).0
		Err(_) => nodes
	}

value_of_top : Net, Str -> Try(Dec, [KeyNotFound])
value_of_top = |nodes, name| nodes.get(name).map_ok(|v| v.value)

grad_of_top : Net, Str -> Try(Dec, [KeyNotFound])
grad_of_top = |nodes, name| nodes.get(name).map_ok(|v| v.grad)

close_top : Try(Dec, [KeyNotFound]), Dec -> Bool
close_top = |actual, expected|
	match actual {
		Ok(a) => (a - expected).abs() < 0.000001
		Err(_) => Bool.False
	}

# %%
# # andy, the expression language
#
# A tiny expression language for building up micrograd graphs inside a string.
#
# ```
# a = 2
# b = -3
# c = 10
# d = a * b + c          # PEMDAS: () then * / then + -
# o = tanh(d / 2)        # functions: tanh
# p = mult(o, add(a, b)) # or use the named forms: add, sub, mult/mul, div
# ```
#
# This part only parses. `Net.from_quote` walks the resulting `Expr` and creates
# one node per sub-expression. The left-hand side names the final node, and every
# intermediate result is labeled with its own canonical sub-expression text.
# Identical sub-expressions (even across lines) share one node.

# %%
Token : [Sym(Str), Number(Dec), Name(Str)]

Expr := [
	Num(Dec),
	Var(Str),
	BinOp([Plus, Minus, Times, DivBy], Expr, Expr),
	Func([Tanh], Expr),
].{

	## Parse one `name = expression` line (comments and blank lines are handled by the caller)
	parse_assignment : Str -> Try((Str, Expr), [ParseError(Str)])
	parse_assignment = |line|
		match line.split_first("=") {
			Err(_) => Err(ParseError("expected `name = expression`"))
			Ok({ before, after }) => {
				name = before.trim()
				if !is_identifier(name) {
					Err(ParseError("'${name}' is not a valid name (use letters, digits and _, not starting with a digit)"))
				} else {
					tokens = tokenize(after)?
					expr = parse(tokens)?
					Ok((name, expr))
				}
			}
		}

	## Canonical text for an expression. Used as the node name for intermediate
	## results, so `x1*w1+x2*w2` and `x1 * w1 + x2 * w2` name the same nodes.
	to_str : Expr -> Str
	to_str = |expr|
		match expr {
			Num(n) => n.to_str()
			Var(name) => name
			BinOp(op, left, right) => {
				p = precedence(expr)
				l = left.to_str()
				r = right.to_str()
				# Left-assoc: the left child only needs parens if it binds looser,
				# the right child also needs them on a tie so `a - (b - c)` stays distinct.
				l_str = if precedence(left) < p "(${l})" else l
				r_str = if precedence(right) <= p "(${r})" else r
				"${l_str} ${op_symbol(op)} ${r_str}"
			}
			Func(f, inner) => "${func_name(f)}(${inner.to_str()})"
		}
}

precedence : Expr -> U8
precedence = |expr|
	match expr {
		BinOp(Plus, _, _) => 1
		BinOp(Minus, _, _) => 1
		BinOp(Times, _, _) => 2
		BinOp(DivBy, _, _) => 2
		_ => 3
	}

func_name : [Tanh] -> Str
func_name = |f|
	match f {
		Tanh => "tanh"
	}

# %%
# ## Tokenizer

# %%
symbols : List(Str)
symbols = ["+", "-", "*", "/", "(", ")", ","]

tokenize : Str -> Try(List(Token), [ParseError(Str)])
tokenize = |src| {
	# Pad every symbol with spaces, then split on whitespace
	padded = symbols.fold(
		src.replace_each("\t", " ").replace_each("\r", " "),
		|acc, sym| acc.replace_each(sym, " ${sym} "),
	)
	words = padded.split_on(" ").drop_if(|w| w.is_empty())

	var $tokens = []
	for word in words {
		token =
			if symbols.contains(word) {
				Sym(word)
			} else if is_identifier(word) {
				Name(word)
			} else {
				match Dec.from_str(word) {
					Ok(n) => Number(n)
					Err(_) => return Err(ParseError("don't understand '${word}'"))
				}
			}
		$tokens = $tokens.append(token)
	}
	Ok($tokens)
}

is_identifier : Str -> Bool
is_identifier = |word|
	match word.to_utf8() {
		[] => Bool.False
		[first, .. as rest] =>
			(is_letter(first) or first == '_') and rest.all(|b| is_letter(b) or is_digit(b) or b == '_')
		}

is_letter : U8 -> Bool
is_letter = |b| (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z')

is_digit : U8 -> Bool
is_digit = |b| b >= '0' and b <= '9'

# %%
# ## Parser
#
# Recursive descent:
#
# ```
# expr    = term (("+" | "-") term)*
# term    = unary (("*" | "/") unary)*
# unary   = "-" unary | primary
# primary = number | name | name "(" args ")" | "(" expr ")"
# ```

# %%
ParseResult : Try((Expr, List(Token)), [ParseError(Str)])

parse : List(Token) -> Try(Expr, [ParseError(Str)])
parse = |tokens| {
	(expr, rest) = parse_expr(tokens)?
	match rest {
		[] => Ok(expr)
		[tok, ..] => Err(ParseError("unexpected ${token_str(tok)} after `${expr.to_str()}`"))
	}
}

parse_expr : List(Token) -> ParseResult
parse_expr = |tokens| {
	(left, rest) = parse_term(tokens)?
	parse_expr_tail(left, rest)
}

parse_expr_tail : Expr, List(Token) -> ParseResult
parse_expr_tail = |left, tokens|
	match tokens {
		[Sym("+"), .. as rest] => {
			(right, after) = parse_term(rest)?
			parse_expr_tail(BinOp(Plus, left, right), after)
		}
		[Sym("-"), .. as rest] => {
			(right, after) = parse_term(rest)?
			parse_expr_tail(BinOp(Minus, left, right), after)
		}
		_ => Ok((left, tokens))
	}

parse_term : List(Token) -> ParseResult
parse_term = |tokens| {
	(left, rest) = parse_unary(tokens)?
	parse_term_tail(left, rest)
}

parse_term_tail : Expr, List(Token) -> ParseResult
parse_term_tail = |left, tokens|
	match tokens {
		[Sym("*"), .. as rest] => {
			(right, after) = parse_unary(rest)?
			parse_term_tail(BinOp(Times, left, right), after)
		}
		[Sym("/"), .. as rest] => {
			(right, after) = parse_unary(rest)?
			parse_term_tail(BinOp(DivBy, left, right), after)
		}
		_ => Ok((left, tokens))
	}

parse_unary : List(Token) -> ParseResult
parse_unary = |tokens|
	match tokens {
		[Sym("-"), .. as rest] => {
			(inner, after) = parse_unary(rest)?
			negated = match inner {
				# `-3` is just a negative literal
				Num(n) => Num(-n)
				# `-x` becomes `-1 * x`, so it still shows up in the graph
				_ => BinOp(Times, Num(-1), inner)
			}
			Ok((negated, after))
		}
		_ => parse_primary(tokens)
	}

parse_primary : List(Token) -> ParseResult
parse_primary = |tokens|
	match tokens {
		[Number(n), .. as rest] => Ok((Num(n), rest))
		[Name(name), Sym("("), .. as rest] => {
			(args, after) = parse_args(rest, [])?
			call = build_call(name, args)?
			Ok((call, after))
		}
		[Name(name), .. as rest] => Ok((Var(name), rest))
		[Sym("("), .. as rest] => {
			(inner, after) = parse_expr(rest)?
			match after {
				[Sym(")"), .. as remaining] => Ok((inner, remaining))
				_ => Err(ParseError("missing `)` after `(${inner.to_str()}`"))
			}
		}
		[tok, ..] => Err(ParseError("expected a number, name or `(`, but found ${token_str(tok)}"))
		[] => Err(ParseError("expression ended early"))
	}

# Parses `arg, arg, ... )` — the opening `(` has already been consumed
parse_args : List(Token), List(Expr) -> Try((List(Expr), List(Token)), [ParseError(Str)])
parse_args = |tokens, acc|
	match tokens {
		[Sym(")"), .. as rest] if acc.is_empty() => Ok((acc, rest))
		_ => {
			(arg, after) = parse_expr(tokens)?
			new_acc = acc.append(arg)
			match after {
				[Sym(","), .. as rest] => parse_args(rest, new_acc)
				[Sym(")"), .. as rest] => Ok((new_acc, rest))
				_ => Err(ParseError("expected `,` or `)` in argument list"))
			}
		}
	}

build_call : Str, List(Expr) -> Try(Expr, [ParseError(Str)])
build_call = |name, args|
	match (name, args) {
		("tanh", [x]) => Ok(Func(Tanh, x))
		("add", [a, b]) => Ok(BinOp(Plus, a, b))
		("sub", [a, b]) => Ok(BinOp(Minus, a, b))
		("mult", [a, b]) => Ok(BinOp(Times, a, b))
		("mul", [a, b]) => Ok(BinOp(Times, a, b))
		("div", [a, b]) => Ok(BinOp(DivBy, a, b))
		("tanh", _) => wrong_arity(name, 1, args)
		("add", _) => wrong_arity(name, 2, args)
		("sub", _) => wrong_arity(name, 2, args)
		("mult", _) => wrong_arity(name, 2, args)
		("mul", _) => wrong_arity(name, 2, args)
		("div", _) => wrong_arity(name, 2, args)
		_ => Err(ParseError("unknown function '${name}' (known: tanh, add, sub, mult, mul, div)"))
	}

wrong_arity : Str, U64, List(Expr) -> Try(Expr, [ParseError(Str)])
wrong_arity = |name, expected, args|
	Err(ParseError("${name} takes ${expected.to_str()} argument(s), got ${args.len().to_str()}"))

token_str : Token -> Str
token_str = |tok|
	match tok {
		Sym(s) => "`${s}`"
		Number(n) => "number ${n.to_str()}"
		Name(n) => "name '${n}'"
	}

# %% generated
display! = |value| echo!("${Str.inspect(value)}\n")

main! = |_args| {
	display!(out_svg)
	display!(out_roc_neuron)
	Ok({})
}
