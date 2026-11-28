app [main!] {
    roclet: "https://github.com/ageron/roclet-display/releases/download/0.4.0/Gv78dUSQfYRU2yvV9HuS5oHYdMfik84S4sgsej6mbjLd.tar.zst",
}

import roclet.Display
import Net

# %%
net : Net
net = {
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
# # Karpathy's neuron, built with the Net API
#
# The same neuron as the andy example, built one node at a
# time. Each call returns the new node and the updated network, and you choose
# every node's name yourself, as in the micrograd video.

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
