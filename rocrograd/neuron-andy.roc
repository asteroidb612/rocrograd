app [main!] {
    roclet: "https://github.com/ageron/roclet-display/releases/download/0.4.0/Gv78dUSQfYRU2yvV9HuS5oHYdMfik84S4sgsej6mbjLd.tar.zst",
}

import roclet.Display
import Net

# %%
# # Rocrograd
#
# Basic Neural Networks in Roc
#
# Inspired by Andrej's videos: <https://www.youtube.com/watch?v=VMj-3S1tku0>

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

after = Net.backprop_from(net, "o")

out_svg = match Net.svg_of(after, "o") {
    Ok(svg) => Display.svg("Computation graph for o, after backprop", svg)
    Err(_) => Display.text("There is no node named o.")
}

# %%
# Goals
# 1) Make it pleasant to explore the design space of neural networks.
#   I am making a game and I have a feature in mind which depends on users training networks.
#   So I want a nice way to explore and share ideas for that. Roc made it easy to add a Domain Specific Language (see code above), which is much nicer than the [plain Roc](https://asteroidb612.github.io/rocrograd/?example=neuron-roc), which has a state to pass around.
#   There's some bugs in the current implementation, but I'm not fixing them until I really understand what's wrong (But thanks for offering, claude).
#
# 2) Learn the performance limits of networks written in pure roc vs with platform support, tensors, GPU, etc
#   I have not done any performance-aware programming on this yet.
#   I ran a small benchmark against Andrej Karpathy's micrograd and George Hotz's tinygrad, and rocrograd is very slow.
#   But once the design settles a bit, there will be a lot of improvements to explore.

# %% generated
display! = |value| echo!("${Str.inspect(value)}\n")

main! = |_args| {
    display!(out_svg)
    Ok({})
}
