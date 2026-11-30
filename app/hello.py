def greet(name: str) -> str:
    cleaned_name = name.strip()

    if not cleaned_name:
        raise ValueError("Name cannot be empty")

    return f"Hello, {cleaned_name}!"