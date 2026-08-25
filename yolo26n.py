from ultralytics import YOLO
import cv2
import time


model = YOLO("yolo26n.pt") # carga el modelo 

camera = cv2.VideoCapture(0) # configurar la camara

if not camera.isOpened(): # verificación si la camara esta abierta
    print("No se pudo abrir la camara")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_time = time.time() # cargar el tiempo actual

while True:
    ret, frame = camera.read()

    if not ret:
        print("Error leyendo la camara")
        break

    results = model.predict( #configuración de la predicción
        frame,
        imgsz=640,
        conf=0.4,
        device="cpu",
        verbose=False


    )

    annotated_frame = results[0].plot() # predicción del modelo

    # calcular FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO26n - CPU", annotated_frame) # mostrar la detección 

    # ESC para salir
    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()