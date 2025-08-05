import base64
import cv2
import numpy as np
import os
from django.shortcuts import render, redirect
from django.conf import settings
from .models import Register

FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'

MODEL_SAVE_DIR = os.path.join(settings.BASE_DIR, 'face_recognition_models')
MODEL_PATH = os.path.join(MODEL_SAVE_DIR, 'face_recognizer.yml')
LABEL_PATH = os.path.join(MODEL_SAVE_DIR, 'labels.npy')

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)


def home(request):
    count_tot = Register.objects.count()
    countp = Register.objects.filter(is_present_today=True).count() # This is your dynamically updated count
    absent = count_tot - countp
    return render(request, 'index.html', {"count": count_tot,"present": countp, "absent": absent})


def register_view(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        department = request.POST.get('department')
        dob = request.POST.get('dob')
        captured_image = request.POST.get('capturedImage')

        if not captured_image:
            return render(request, "result.html", {"message": "No image captured!"})

        try:
            # Decode and save image
            _, imgstr = captured_image.split(';base64,')
            img_data = base64.b64decode(imgstr)
            np_data = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(np_data, cv2.IMREAD_COLOR)

            # Ensure MEDIA_ROOT directory exists
            os.makedirs(settings.MEDIA_ROOT, exist_ok=True)

            filename = f"{name.replace(' ', '_')}_{dob.replace('-', '')}.jpg"
            path = os.path.join(settings.MEDIA_ROOT, filename)
            cv2.imwrite(path, img)

            # Save user
            student = Register.objects.create(name=name, department=department, dob=dob, face=filename)

            # Train recognizer after saving the new user
            train_result = train_model()
            if train_result:
                return render(request, 'result.html', {'message': "✅ Registered and model trained!"})
            else:
                return render(request, 'result.html', {'message': "⚠️ Registered but model training failed!"})

        except Exception as e:
            return render(request, "result.html", {"message": f"Registration failed: {str(e)}"})

    return render(request, 'register.html')

def train_model():
    try:
        if face_cascade.empty():
            print(f"[Error] Cannot load face cascade from {FACE_CASCADE_PATH}. Cannot train model.")
            return False

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces = []
        labels = []
        label_dict = {}
        current_id = 0

        for user in Register.objects.all():
            image_path = getattr(user.face, 'path', os.path.join(settings.MEDIA_ROOT, str(user.face)))

            if not os.path.exists(image_path):
                print(f"[Warning] Image not found at: {image_path}")
                continue

            label = user.name

            image = cv2.imread(image_path)
            if image is None:
                print(f"[Warning] Failed to load image: {image_path}")
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            face_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(30, 30))

            if len(face_rects) == 0:
                print(f"[Warning] No face detected in: {image_path}")
                continue

            for (x, y, w, h) in face_rects:
                roi = gray[y:y+h, x:x+w]
                roi = cv2.resize(roi, (100, 100))

                if label not in label_dict:
                    label_dict[label] = current_id
                    current_id += 1

                faces.append(roi)
                labels.append(label_dict[label])
                break

        if faces and labels:
            print(f"[Info] Training on {len(faces)} face(s)...")
            recognizer.train(faces, np.array(labels))
            recognizer.save(MODEL_PATH)
            np.save(LABEL_PATH, label_dict)
            print("[Success] Model training completed.")
            return True
        else:
            print("[Error] No valid face data found. Model not trained.")
            return False

    except Exception as e:
        print(f"[Exception] Model training error: {str(e)}")
        return False

def view_students(request):
    student = Register.objects.all()
    return render(request, 'view_students.html', {'student': student})


def departments_view(request):
    countd = Register.objects.filter(department='developers').count()
    countt = Register.objects.filter(department='Testers').count()
    countm = Register.objects.filter(department='Management').count()
    counts = Register.objects.filter(department='Social_media').count()
    countdigital = Register.objects.filter(department='Digital_Marketing').count()

    dev = Register.objects.filter(department='developers').all()
    test = Register.objects.filter(department='Testers').all()
    manage = Register.objects.filter(department='Management').all()
    social = Register.objects.filter(department='Social_media').all()
    # Fixed typo: Digital_Margeting -> Digital_Marketing
    digital = Register.objects.filter(department='Digital_Marketing').all()

    return render(request, 'department.html', {
        "developer_count": countd,
        "testers_count": countt,
        "management_count": countm,
        "social_media_count": counts,
        "digi": countdigital,
        "dev": dev,
        "test": test,
        "manage": manage,
        "social": social,
        "digital": digital
    })
 
def take_attendance(request):
    count_tot = Register.objects.count()  # Total registered users
    countp = Register.objects.filter(is_present_today=True).count() # This is your dynamically updated count
    absent = count_tot - countp
    if request.method == 'POST':
        base64_image = request.POST.get("take_capturedImage")

        if not base64_image:
            return render(request, "result.html", {"message": "No image received!"})

        try:
            _, imgstr = base64_image.split(';base64,')
            img_data = base64.b64decode(imgstr)
            nparr = np.frombuffer(img_data, np.uint8)
            captured_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if captured_image is None:
                return render(request, "result.html", {"message": "❌ Invalid image data"})

        except Exception as e:
            return render(request, "result.html", {"message": f"Image decode failed: {e}"})

        if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_PATH):
            return render(request, "result.html", {"message": "❌ No trained model found. Please register users first."})

        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(MODEL_PATH)
            label_dict = np.load(LABEL_PATH, allow_pickle=True).item()
            label_map = {v: k for k, v in label_dict.items()}

            gray = cv2.cvtColor(captured_image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) == 0:
                return render(request, "result.html", {"message": "❌ No face detected in the image."})

            best_match = None
            best_confidence = float('inf')
            countp=0
            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                # Resize ROI to match training data
                roi = cv2.resize(roi, (100, 100))
                
                label_id, confidence = recognizer.predict(roi)
                
                # Lower confidence means better match
                if confidence < best_confidence:
                    best_confidence = confidence
                    best_match = label_map.get(label_id, "Unknown")

            # Adjust confidence threshold - you may need to tune this value
            confidence_threshold = 90  # Increased threshold for better matching

            if best_confidence < confidence_threshold:
                try:
                    user_to_mark = Register.objects.get(name=best_match)
                    present = Register.objects.filter(is_present_today=True).count()

                    if not user_to_mark.is_present_today:
                        user_to_mark.is_present_today = True
                        user_to_mark.save()
                        message = f"✅ Attendance marked for {best_match}! (Confidence: {best_confidence:.1f})"

                    else:
                        message = f"ℹ️ {best_match} is already marked present today. (Confidence: {best_confidence:.1f})"
                # The 'except' block must immediately follow the 'try' block (or another 'except')
                except Register.DoesNotExist:
                    message = f"❌ Recognized '{best_match}', but user not found in database for attendance. (Confidence: {best_confidence:.1f})"
                except Exception as e:
                    message = f"❌ Error updating attendance for {best_match}: {str(e)}"

                return render(request, "index.html", {
                    "countof": countp,
                    "count": count_tot,
                    "absent": absent,
                    "present": present,
                    "message": message,
                })
            else:
                return render(request, "result.html", {
                    "message": f"❌ Face not recognized. Best match: {best_match} (Confidence: {best_confidence:.1f})"
                })
        except Exception as e:
            return render(request, "result.html", {"message": f"❌ Error during face recognition: {str(e)}"})
    return render(request, "take_attendance.html" )

def retrain_model(request):
    """Manual model retraining endpoint"""
    if request.method == 'POST':
        result = train_model()
        if result:
            return render(request, "result.html", {"message": "✅ Model retrained successfully!"})
        else:
            return render(request, "result.html", {"message": "❌ Model retraining failed!"})
    
    return render(request, "retrain.html")

from django.shortcuts import get_object_or_404
from django.shortcuts import render, get_object_or_404, redirect
from .models import Register
# Assuming you have a ModelForm named RegisterForm




def delete_student(request, id):
    student = get_object_or_404(Register, id=id)
    student.delete()
    return redirect('view_students')  # Replace with your student list view name


def edit_student(request, id):
    student = get_object_or_404(Register, id=id)
    
    if request.method == 'POST':
        student.name = request.POST.get('name')
        student.department = request.POST.get('department')
        student.dob = request.POST.get('dob')
        
        # Handle image upload if provided
        if 'face' in request.FILES:
            student.face = request.FILES['face']
        
        student.save()
        return redirect('view_students')  # Replace with your student list view name
    
    return render(request, 'edit_student.html', {'student': student})
def update_student(request, id):
    student = get_object_or_404(Register, id=id)
    
    if request.method == 'POST':
        student.name = request.POST.get('name')
        student.department = request.POST.get('department')
        student.dob = request.POST.get('dob')
        
        # Handle image upload if provided
        if 'face' in request.FILES:
            student.face = request.FILES['face']
        
        student.save()
        return redirect('view_students')  # Replace with your student list view name
    
    return render(request, 'edit_student.html', {'student': student})