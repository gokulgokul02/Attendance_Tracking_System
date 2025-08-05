
from django.contrib import admin
from django.urls import path
from . import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    path('',views.home,name="home"),
    path('register',views.register_view,name="register"),
    path('view_students',views.view_students,name="view_students"),
    path('take_attendance',views.take_attendance,name="take_attendance"),
    path('departments_view',views.departments_view,name="departments_view"),
    path('delete_student/<int:id>',views.delete_student,name="delete_student"),
    path('edit_student/<int:id>',views.edit_student,name="edit_student"),
    path('update_student/<int:id>',views.update_student,name="update_student"),

]+ static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
