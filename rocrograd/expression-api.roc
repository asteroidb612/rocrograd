app [main!] {
    roclet: "https://github.com/ageron/roclet-display/releases/download/0.4.0/Gv78dUSQfYRU2yvV9HuS5oHYdMfik84S4sgsej6mbjLd.tar.zst",
}

import roclet.Display
import Net

# %%
net : Net
net = {
    var $net = Net.empty

    (a, $net) = $net.new(2, "a")
    (b, $net) = $net.new(-3, "b")
    (c, $net) = $net.new(10, "c")
    (f, $net) = $net.new(-2, "f")

    (e, $net) = $net.multiply(a, b, "e")
    (d, $net) = $net.add(e, c, "d")
    (_l, $net) = $net.multiply(d, f, "L")

    $net
}

# %%
# # Karpathy's first expression, built with the Net API
#
# The same expression as the andy example, built one node at a
# time. Each call returns the new node and the updated network.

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
