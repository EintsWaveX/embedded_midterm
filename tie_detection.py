import requests
import cv2
import cvlib as cv
from cvlib.object_detection import draw_bbox

# class VideoCapture:
#     def __init__(self, name):
#         self.cap = cv2.VideoCapture(name)
#         self.q = queue.Queue()
#         t = threading.Thread(target=self._reader)
#         t.daemon = True
#         t.start()
    
#     def _reader(self):
#         while True:
#             ret, frame = self.cap.read()
#             if not ret:
#                 break
#             if not self.q.empty():
#                 try:
#                     self.q.get_nowait()
#                 except queue.Empty:
#                     pass
#             self.q.put(frame)

#     def read(self):
#         return self.q.get()    

URL = "http://172.28.154.167"
cap = cv2.VideoCapture(URL + ":81/stream")

if __name__ == '__main__':
    requests.get(URL + "/control?var=framesize&val={}".format(8))

    while True:
        if cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue

            bbox, labels, conf = cv.detect_common_objects(frame, model='yolov3')

            tie_bbox = []
            tie_conf = []
            for i, label in enumerate(labels):
                if label == 'tie':
                    tie_bbox.append(bbox[i])
                    tie_conf.append(conf[i])

            im = draw_bbox(frame, tie_bbox, ['tie']*len(tie_bbox), tie_conf)

            for i, box in enumerate(tie_bbox):
                x, y, w, h = box
                cv2.putText(im, f"Tie {tie_conf[i]:.2f}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                print(f"Tie {tie_conf[i]:.2f}")

            cv2.imshow('Tie Detection - AI Thinker', im)

            key = cv2.waitKey(3)
            if key == 27:  # ESC to quit
                break

    cv2.destroyAllWindows()
    cap.release()
