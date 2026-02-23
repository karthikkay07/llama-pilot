def route_backend(choice):

    if choice == "gpu":
        return "cuda"

    return "cpu"
