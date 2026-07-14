import re

from django.core.exceptions import ValidationError


class ComplexityValidator:
    _CLASSES = (
        (re.compile(r'[a-zа-яё]'), 'строчные буквы'),
        (re.compile(r'[A-ZА-ЯЁ]'), 'заглавные буквы'),
        (re.compile(r'[0-9]'), 'цифры'),
        (re.compile(r'[^a-zA-Zа-яА-ЯёЁ0-9]'), 'спецсимволы'),
    )
    MIN_CLASSES = 3

    def validate(self, password, user=None):
        matched = sum(1 for pattern, _ in self._CLASSES if pattern.search(password))
        if matched < self.MIN_CLASSES:
            raise ValidationError(
                f'Пароль должен содержать минимум {self.MIN_CLASSES} из 4 типов символов '
                '(строчные, заглавные, цифры, спецсимволы).',
                code='password_too_simple',
            )

    def get_help_text(self):
        return f'Пароль должен содержать минимум {self.MIN_CLASSES} из 4 типов символов (строчные, заглавные, цифры, спецсимволы).'
