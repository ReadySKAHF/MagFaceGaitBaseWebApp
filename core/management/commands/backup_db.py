import os
import subprocess
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = 'Резервная копия БД (pg_dump), зашифрованная BACKUP_ENCRYPTION_KEY (SR-11)'

    def add_arguments(self, parser):
        parser.add_argument('--output-dir', default=str(settings.BASE_DIR / 'backups'))

    def handle(self, *args, **options):
        key = os.environ.get('BACKUP_ENCRYPTION_KEY')
        if not key:
            raise CommandError(
                'BACKUP_ENCRYPTION_KEY не задан в окружении. Сгенерировать: '
                'python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
            )

        output_dir = Path(options['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)

        db = settings.DATABASES['default']
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        dump_path = output_dir / f'uniface_{timestamp}.sql'
        encrypted_path = dump_path.with_suffix('.sql.enc')

        env = os.environ.copy()
        env['PGPASSWORD'] = db['PASSWORD']
        result = subprocess.run(
            [
                'pg_dump', '-h', db['HOST'] or 'localhost', '-p', str(db['PORT'] or 5432),
                '-U', db['USER'], '-d', db['NAME'], '-f', str(dump_path),
            ],
            env=env, capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise CommandError(f'pg_dump завершился с ошибкой: {result.stderr}')

        from cryptography.fernet import Fernet
        fernet = Fernet(key.encode())
        encrypted_path.write_bytes(fernet.encrypt(dump_path.read_bytes()))
        dump_path.unlink()

        self.stdout.write(self.style.SUCCESS(f'Резервная копия сохранена: {encrypted_path}'))
