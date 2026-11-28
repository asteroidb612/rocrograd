app [main!] {
    roclet: "https://github.com/ageron/roclet-display/releases/download/0.4.0/Gv78dUSQfYRU2yvV9HuS5oHYdMfik84S4sgsej6mbjLd.tar.zst",
}

import roclet.Display
import Net

# %%
net : Net
net =
    \\
    \\    a = 2
    \\    b = -3
    \\    c = 10
    \\    f = -2
    \\
    \\    e = a * b
    \\    d = e + c
    \\    L = d * f
    \\

# %%
# # Karpathy's first expression, in andy
#
# The opening example from the micrograd video: no `tanh`, just `+` and `*`.
# Each line names one node, so `e`, `d`, and `L` match the video's labels.
# Edit the cell above and the graph below redraws.

# %%
# ## Backprop
# A single sweep from `L` fills in every gradient: the derivative of `L` with
# respect to each node.

# %%
after = Net.backprop_from(net, "L")

# %%
# ## The computation graph
# Every value is a box showing its data and gradient, and every operation is a
# circle. The layout is done in pure Roc by `Net.svg`.

# %%
out_svg = match Net.svg_of(after, "L") {
    Ok(svg) => Display.svg("Computation graph for L, after backprop", svg)
    Err(_) => Display.text("There is no node named L.")
}

# %% generated
display! = |value| echo!("${Str.inspect(value)}\n")

main! = |_args| {
    display!(out_svg)
    Ok({})
}
