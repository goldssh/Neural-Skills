# Contributing

**English** | [Português](CONTRIBUTING.pt-BR.md)

Contesting the results is as welcome as improving the code.

## Set up and test

```
python install.py
python -m pytest tests -q
```

The tests run on the processor. To run only the quick ones, add `-k "not end_to_end and not txt_to_validated"`.

## Before a pull request

- One change per pull request, with a test that fails without it.
- A change to answers or routing needs numbers from `benchmark/run.py` before and after. Send both result files.
- Every published question set is spent. To claim that something got better, write new questions first, commit them with the bar you want to reach, and run once.
- Report what got worse too.
- `.nskill` packages come from strangers. A new field needs a check in `nformat.py` and a line in [docs/FORMAT.md](docs/FORMAT.md).
- New data, for training or for tests, must come with its origin and licence. Without them it cannot go in.

## Especially useful

- Questions written by someone who did not write the code.
- Results on other graphics cards, other systems and other models.
- Packages that `validate` judges wrongly.
- Languages other than English and Portuguese.

Contributions are published under the project's [license](LICENSE), CC BY-NC-SA 4.0.
