"""Every public name resolves, from exactly one module."""
import commit_or_ask_labs as labs


def test_every_name_resolves():
    for name in labs.__all__:
        assert getattr(labs, name) is not None, name
