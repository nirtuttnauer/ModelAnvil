# My plugin

Starter plugin for ModelAnvil. It shows one of each contribution type; delete the ones you don't need
(and their permissions) before you pack it.

    python manage.py plugin validate plugins/my-plugin
    python manage.py plugin test-tool plugins/my-plugin reverse_text '{"text": "hello"}'
    python manage.py plugin pack plugins/my-plugin

Then upload the .zip on the Plugins page. See docs/plugins.md for the full reference.
