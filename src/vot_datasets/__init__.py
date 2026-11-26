"""Dataset readers for the VOT evaluation toolkit.

A reader is a :class:`DatasetReader` subclass that knows one dataset layout. The toolkit
finds the readers through entry points (see ``pyproject.toml``) and asks each of them to
list the sequences of a dataset folder and to read one sequence. A reader answers
``None`` for a folder it does not recognise, so that the others get their turn.

Data is read in place; nothing is converted or copied.
"""

from .reader import DatasetReader, SequenceContent

__version__ = "0.1.0"

__all__ = ["DatasetReader", "SequenceContent", "__version__"]
