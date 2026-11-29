from ultralytics import YOLO
import cv2 as cv
from pathlib import Path

video_path = Path("/Users/hassanali/Site-Safety-Vision/video2.ts")
model_path = Path("models/Best Model.pt")
output_path = Path(__file__).with_name("video2_predicted.mp4")

if not video_path.is_file():
	raise FileNotFoundError(f"Video not found: {video_path}")
if not model_path.is_file():
	raise FileNotFoundError(f"Model not found: {model_path}")

model = YOLO(str(model_path))
video = cv.VideoCapture(str(video_path))

if not video.isOpened():
	raise RuntimeError(f"Could not open video: {video_path}")

fps = video.get(cv.CAP_PROP_FPS) or 30
width = int(video.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv.CAP_PROP_FRAME_HEIGHT))
writer = cv.VideoWriter(
	str(output_path),
	cv.VideoWriter_fourcc(*"mp4v"),
	fps,
	(width, height),
)

if not writer.isOpened():
	video.release()
	raise RuntimeError(f"Could not create output video: {output_path}")

try:
	while True:
		success, frame = video.read()
		if not success:
			break

		results = model(frame, verbose=False)
		annotated_frame = results[0].plot()
		writer.write(annotated_frame)

		cv.imshow("YOLO video predictions", annotated_frame)
		if cv.waitKey(1) & 0xFF == ord("q"):
			break
finally:
	video.release()
	writer.release()
	cv.destroyAllWindows()

print(f"Saved predictions to: {output_path}")
