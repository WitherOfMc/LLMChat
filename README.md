# LLMChat

A local chat app for OpenAI-compatible APIs, with saved chats and a five-page notepad.

- Attach images, PDFs and text files (images need a model that can see them; PDFs are sent as text)
- Organize saved chats with folders and tags
- Pin chats to the top, and let the model title new chats
- Set the model's thinking (auto, off, low, high, max) and read its reasoning
- Continue a reply that stopped early
- A console window with a live reply log and commands (type `help`)

## Run from source

    pip install -r requirements.txt
    python app7.py

## Windows .exe

Open the **Actions** tab, pick the latest **Build Windows exe** run and download the
**LLMChat-windows** artifact. Pushing a tag such as `v1.0` also attaches the exe to a release.

Put `LLMChat.exe` in its own folder: `config.json` (including your API key), `chats/` and
`notepad.json` are created next to it. Closing the console window stops the app.
