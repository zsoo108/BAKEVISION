"""Private stdio worker. One model instance is shared by all photo requests."""
import base64
import contextlib
import json
import sys

from backend.database.store import DomainError


def main():
    replies = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        from backend.services.dino_clip import DinoClip, photo_clip_configuration

        prompts, class_ids = photo_clip_configuration()
        engine = DinoClip(clip_prompt_sets=prompts, class_ids=class_ids)
        for line in sys.stdin.buffer:
            request = json.loads(line)
            try:
                options = {'trial': request.get('trial', False)}
                if request.get('camera'):
                    options['camera'] = True
                result = engine.analyze(base64.b64decode(request['image']), request['products'], **options)
                response = {'result': result}
            except DomainError as error:
                response = {'error': {'status': error.status, 'code': error.code, 'message': error.message}}
            replies.write(json.dumps(response).encode('ascii') + b'\n')
            replies.flush()


if __name__ == '__main__':
    main()
