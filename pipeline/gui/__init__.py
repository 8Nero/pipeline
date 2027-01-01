def main():
    """The command `gui`."""
    print("The page opens in a few seconds", flush=True)     # these imports take a while
    from .server import main
    main()
