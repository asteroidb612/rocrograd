app [main!] {
    roclet: "https://github.com/ageron/roclet-display/releases/download/0.4.0/Gv78dUSQfYRU2yvV9HuS5oHYdMfik84S4sgsej6mbjLd.tar.zst",
}

import roclet.Display
import Net

# %%
net : Net
net =
    \\
    \\    x1 = 2
    \\    x2 = 0
    \\
    \\    w1 = -3
    \\    w2 = 1
    \\
    \\    b  = 6.8813735870195432
    \\
    \\    o  = tanh(x1*w1 + x2*w2 + b)
    \\

# %%
# # Karpathy's neuron, in andy
#
# The cell above is the whole network, written in andy, rocrograd's little
# expression language: one `name = expression` per line, with `+ - * /`,
# parentheses, and `tanh(...)`. Edit it and the graph below redraws. Intermediate results are
# named by their canonical text, so `x1*w1` becomes the shared node `x1 * w1`.
# The whole notebook is pure Roc, evaluated in WebAssembly in your browser.

# %%
# ## Backprop
# A single sweep from `o` fills in every gradient: the derivative of `o` with
# respect to each node.

# %%
after = Net.backprop_from(net, "o")

# %%
# ## The computation graph
# Every value is a box showing its data and gradient, and every operation is a
# circle. The layout is done in pure Roc by `Net.svg`.

# %%
out_svg = match Net.svg_of(after, "o") {
    Ok(svg) => Display.svg("Computation graph for o, after backprop", svg)
    Err(_) => Display.text("There is no node named o.")
}

# %% generated
display! = |value| echo!("${Str.inspect(value)}\n")

main! = |_args| {
    display!(out_svg)
    Ok({})
}
