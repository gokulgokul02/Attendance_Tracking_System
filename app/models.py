from django.db import models

class Register(models.Model):
    name = models.CharField(max_length=50)
    department = models.CharField(max_length=50)
    dob = models.DateField()
    face = models.ImageField(upload_to='faces/', blank=True, null=True) 
    is_present_today = models.BooleanField(default=False)

    def __str__(self):
        return self.name
