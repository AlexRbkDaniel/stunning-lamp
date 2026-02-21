# stunning-lamp
Generative AI Use Case: Summarize Dialogue

## Create the Virtual Environment
Tell Python to create a virtual environment right here. It is standard practice to name this hidden folder .venv:

```python3 -m venv .venv ```

## Activate the Virtual Environment
Before you install anything, you have to "turn on" the sandbox so Python knows to use it:

```source .venv/bin/activate```

## Set up Required Dependencies
For reference, you will need the packages below to run this lab. These are already installed in this lab environment so you can just comment it out.
```
pip install -U \
     torch==2.5.1 \
     datasets==4.5.0 \
     transformers==4.38.2
```

**Note**: The `datasets` library has been updated to version 4.5.0 for compatibility with pandas 3.0+. The older version (2.17.0) is not compatible with newer pandas versions.

