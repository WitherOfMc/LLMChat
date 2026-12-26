# LLMChat

A local chat app for OpenAI-compatible APIs, with saved chats and a five-page notepad.

- Attach images, PDFs and text files (images and PDFs need a model that can read them)
- Organize saved chats with folders and tags
- Turn the model's thinking on or off (for APIs that accept a `thinking` setting)
- Continue a reply that stopped early

## Run from source

    pip install -r requirements.txt
    python app7.py

## Windows .exe

Open the **Actions** tab, pick the latest **Build Windows exe** run and download the
**LLMChat-windows** artifact. Pushing a tag such as `v1.0` also attaches the exe to a release.

Put `LLMChat.exe` in its own folder: `config.json` (including your API key), `chats/` and
`notepad.json` are created next to it. Closing the console window stops the app.
