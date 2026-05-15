# secfilerbot

A simple chatbot interface to construct SEC xml files, using [secfiler](https://github.com/john-friedman/secfiler). Part of [datamule](https://datamule.xyz/resources#open_source).


```python
from secfilerbot import app

# uses os.environ["OPENROUTER_API_KEY"] for authentication, so make sure to set that environment variable before running this script
app.run()
```

![alt text](image.png)