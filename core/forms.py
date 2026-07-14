from django import forms
from .models import Person, PersonPhoto, Camera, Room, Device
from django.conf import settings


class RoomForm(forms.ModelForm):
    class Meta:
        model = Room
        fields = ['name', 'description']
        widgets = {
            'name': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Входная группа, 1 этаж'}),
            'description': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Примечание'}),
        }
        labels = {
            'name': 'Название',
            'description': 'Описание',
        }


class PersonForm(forms.ModelForm):
    class Meta:
        model = Person
        fields = ['full_name', 'faculty', 'group_number', 'notes']
        widgets = {
            'full_name': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Иванов Иван Иванович'}),
            'faculty': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Факультет'}),
            'group_number': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Группа'}),
            'notes': forms.Textarea(attrs={'class': 'form-input', 'rows': 3, 'placeholder': 'Примечания'}),
        }
        labels = {
            'full_name': 'ФИО',
            'faculty': 'Факультет',
            'group_number': 'Группа',
            'notes': 'Примечания',
        }


class PersonPhotoForm(forms.ModelForm):
    class Meta:
        model = PersonPhoto
        fields = ['image']
        widgets = {
            'image': forms.FileInput(attrs={'class': 'form-input', 'accept': 'image/*'}),
        }


class CameraForm(forms.ModelForm):
    class Meta:
        model = Camera
        fields = ['room', 'name', 'source', 'mode', 'is_active']
        widgets = {
            'room': forms.Select(attrs={'class': 'form-input'}),
            'name': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Камера входа'}),
            'source': forms.TextInput(attrs={'class': 'form-input', 'placeholder': '0 или rtsp://...'}),
            'mode': forms.Select(attrs={'class': 'form-input'}),
            'is_active': forms.CheckboxInput(attrs={'class': 'form-checkbox'}),
        }
        labels = {
            'room': 'Комната',
            'name': 'Название',
            'source': 'Источник',
            'mode': 'Что определяет камера',
            'is_active': 'Активна',
        }
        help_texts = {
            'source': '0 – встроенная вебкамера, rtsp://... или http://... – IP-камера',
            'mode': 'Лицо – определяет личность; Походка – определяет опасное поведение (не личность)',
        }


class DeviceForm(forms.ModelForm):
    class Meta:
        model = Device
        fields = ['person', 'name', 'is_active']
        widgets = {
            'person': forms.Select(attrs={'class': 'form-input'}),
            'name': forms.TextInput(attrs={'class': 'form-input', 'placeholder': 'Huawei Watch Fit 3'}),
            'is_active': forms.CheckboxInput(attrs={'class': 'form-checkbox'}),
        }
        labels = {
            'person': 'Человек',
            'name': 'Название устройства',
            'is_active': 'Активно',
        }


class AppSettingsForm(forms.Form):
    recognition_threshold = forms.FloatField(
        label='Порог распознавания',
        min_value=0.0,
        max_value=1.0,
        initial=settings.RECOGNITION_THRESHOLD,
        widget=forms.NumberInput(attrs={'class': 'form-input', 'step': '0.01'}),
        help_text='Минимальный cosine similarity для распознавания (0.0–1.0)',
    )
    danger_threshold = forms.FloatField(
        label='Порог опасного поведения',
        min_value=0.0,
        max_value=1.0,
        initial=settings.DANGER_THRESHOLD,
        widget=forms.NumberInput(attrs={'class': 'form-input', 'step': '0.05'}),
        help_text='Risk-score походки, начиная с которого поведение считается опасным (0.0–1.0)',
    )
    recognition_device = forms.ChoiceField(
        label='Устройство распознавания лиц',
        choices=[
            ('auto', 'Автоматически (GPU, если доступен)'),
            ('cuda', 'GPU (CUDA)'),
            ('cpu', 'CPU'),
        ],
        initial=getattr(settings, 'RECOGNITION_DEVICE', 'auto'),
        widget=forms.Select(attrs={'class': 'form-input'}),
        help_text='На чём считается эмбеддинг MagFace. Переключается сразу, без перезапуска сервера.',
    )


class LogFilterForm(forms.Form):
    from .models import Camera, Person

    camera = forms.ModelChoiceField(
        queryset=Camera.objects.all(),
        required=False,
        empty_label='Все камеры',
        label='Камера',
        widget=forms.Select(attrs={'class': 'form-input'}),
    )
    person = forms.ModelChoiceField(
        queryset=Person.objects.all(),
        required=False,
        empty_label='Все люди',
        label='Человек',
        widget=forms.Select(attrs={'class': 'form-input'}),
    )
    date_from = forms.DateField(
        required=False,
        label='Дата с',
        widget=forms.DateInput(attrs={'class': 'form-input', 'type': 'date'}),
    )
    date_to = forms.DateField(
        required=False,
        label='Дата по',
        widget=forms.DateInput(attrs={'class': 'form-input', 'type': 'date'}),
    )
    known = forms.ChoiceField(
        choices=[('', 'Все'), ('yes', 'Известные'), ('no', 'Неизвестные')],
        required=False,
        label='Статус',
        widget=forms.Select(attrs={'class': 'form-input'}),
    )
