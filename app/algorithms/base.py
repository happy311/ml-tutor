class Algorithm:
    """Add a new card by subclassing this and listing it in __init__.py."""
    name = ""
    about = ""
    tasks = ()
    scale = False
    inputs, params = {}, {}

    def build(self, task): raise NotImplementedError
    def explain(self, model, names, task, log): raise NotImplementedError
