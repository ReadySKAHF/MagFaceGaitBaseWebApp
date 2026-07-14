from django.core.management.base import BaseCommand

from core.integrity import compute_checksum
from core.models import GaitTemplate, PersonPhoto


class Command(BaseCommand):
    help = 'Проверка целостности биометрических шаблонов (SR-12)'

    def handle(self, *args, **options):
        mismatches = 0
        checked = 0

        for model in (PersonPhoto, GaitTemplate):
            for row in model.objects.all():
                checked += 1
                expected = compute_checksum(row.person_id, row.embedding)
                if expected != row.integrity_checksum:
                    mismatches += 1
                    self.stderr.write(self.style.ERROR(
                        f'{model.__name__}#{row.pk} (person_id={row.person_id}): '
                        f'контрольная сумма не совпадает – запись могла быть изменена в обход приложения'
                    ))

        if mismatches:
            self.stderr.write(self.style.ERROR(f'Проверено {checked}, расхождений: {mismatches}'))
        else:
            self.stdout.write(self.style.SUCCESS(f'Проверено {checked} записей, расхождений не найдено'))
