import base64
from types import SimpleNamespace
from unittest.mock import Mock


def test_tts_returns_mp3(client, fb, monkeypatch):
    mp3 = b'ID3\x04\x00\x00'
    audio = SimpleNamespace(data=base64.b64encode(mp3).decode('ascii'))
    choice = SimpleNamespace(finish_reason='stop', message=SimpleNamespace(audio=audio))
    create = Mock(return_value=SimpleNamespace(choices=[choice]))
    monkeypatch.setattr(fb.client.chat.completions, 'create', create)

    response = client.post('/api/tts', json={'text': 'Hola a todos.', 'language': 'es'})

    assert response.status_code == 200
    assert response.mimetype == 'audio/mpeg'
    assert response.data == mp3
    create.assert_called_once()
    request = create.call_args.kwargs
    assert request['model'] == 'gpt-audio-1.5'
    assert request['audio']['format'] == 'mp3'
    assert request['messages'][-1]['content'] == 'Hola a todos.'
