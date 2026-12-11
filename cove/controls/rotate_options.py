def rotations(options, answer):
    if not options or len(set(options)) != len(options) or answer not in options:
        raise ValueError("Rotation needs distinct options including the answer")
    for shift in range(len(options)):
        yield shift, options[shift:] + options[:shift], answer
