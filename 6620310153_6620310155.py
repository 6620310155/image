import os
import cv2
import numpy as np # type: ignore
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
 
# ------------------- ฟังก์ชันตรวจข้อสอบ -------------------
def contours_rec(contours):
    rectcon = []   # list เก็บ ขอบ
    for i in contours:
        area = cv2.contourArea(i)
        if area > 50:
            peri = cv2.arcLength(i, True)   # ture ขอบที่ไม่มีอะไรตัตขาด
            approx = cv2.approxPolyDP(i, 0.02 * peri, True)
            if len(approx) == 4:
                rectcon.append(i)
    rectcon = sorted(rectcon, key=cv2.contourArea, reverse=True)  # (box) max -> min or big -> smal
    return rectcon
 
def getcorner(cont):
    peri = cv2.arcLength(cont, True)
    approx = cv2.approxPolyDP(cont, 0.02 * peri, True)
    return approx
 
def reorder(myPoints):
    mypoints = myPoints.reshape((4, 2))
    mypointsnew = np.zeros((4,1,2),np.int32)
 
    add = mypoints.sum(1)  # รวมบวกกะน
    mypointsnew[0] = mypoints[np.argmin(add)] # ค่าน้อยสุด
    mypointsnew[3] = mypoints[np.argmax(add)]  # มากสุด
 
    diff = np.diff(mypoints, axis=1)
    mypointsnew[1] = mypoints[np.argmin(diff)]
    mypointsnew[2] = mypoints[np.argmax(diff)]
    return mypointsnew
 
# ------------------- GUI Class -------------------
class ExamCheckerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Exam Checker")
        self.root.geometry("1200x750")
 
        # ปุ่มอัปโหลด
        self.btn_upload = tk.Button(root, text="Select Image", command=self.upload_file)
        self.btn_upload.pack(pady=10)
 
        # กรอบแสดงรูป
        self.frame_images = tk.Frame(root)
        self.frame_images.pack(pady=10)
 
        self.lbl_original = tk.Label(self.frame_images, text="Original Image")
        self.lbl_original.pack(side="left", padx=10)
 
        self.lbl_processed = tk.Label(self.frame_images, text="Processed Image")
        self.lbl_processed.pack(side="right", padx=10)
 
        # ปุ่มประมวลผล
        self.btn_process = tk.Button(root, text="RUN", command=self.process_exam) # function 81
        self.btn_process.pack(pady=10)
 
        # กล่องข้อความผลลัพธ์ (ใหญ่ขึ้น)
        tk.Label(root, text="Result:").pack()
        self.txt_result = tk.Text(root, height=25, wrap="word")   # ⬅️ ปรับใหญ่ขึ้น
        self.txt_result.pack(fill="both", expand=True, padx=10, pady=10)
 
        self.image_path = None
 
    # ------------------- เลือกไฟล์ -------------------
    def upload_file(self):
        filetypes = [("Image files", "*.png;*.jpg;*.jpeg;*.bmp"), ("All files", "*.*")]
        filepath = filedialog.askopenfilename(title="Select exam image", filetypes=filetypes)
        if filepath:
            self.image_path = filepath
            img = Image.open(filepath)
            img.thumbnail((350, 350))   # ⬅️ ย่อเล็กลง
            img_tk = ImageTk.PhotoImage(img)
            self.lbl_original.configure(image=img_tk)
            self.lbl_original.image = img_tk
 
    # ------------------- ประมวลผลข้อสอบ -------------------
    def process_exam(self):
        if not self.image_path:  # part error
            messagebox.showwarning("Alert", "Please select exam image!")
            return
 
        img = cv2.imread(self.image_path) # import image part
 
        if img is None:              # open image error
            messagebox.showerror("Error", "Cannot open file")
            return
 
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
 
        # ตรวจกลับหัว
        sum = 0
       
        for i in range(10):
            for j in range(((gray.shape[1]) - 50), gray.shape[1]): #
                if gray[i,j] < 100:
                    sum += 1
        if sum< 50:
            img = cv2.rotate(img, cv2.ROTATE_180)
            gray = cv2.rotate(gray, cv2.ROTATE_180)
 
 
        blur = cv2.GaussianBlur(gray, (5, 5), 1)
        canny = cv2.Canny(blur, 10, 50)  # หาคอบ
 
        # หาขอบ
        contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) # ขอบชัดขึ้น
        rectcon = contours_rec(contours)  # function 9  เก็บ box 3 box  4เหลียม
 
        if len(rectcon) < 2:  # มี box < 2 ?
            messagebox.showerror("Error", "ไม่เจอกรอบข้อสอบหรือรหัสนักศึกษา")
            return
 
        boxscore = getcorner(rectcon[0])          # 21
        boxstid = getcorner(rectcon[1])
 
        boxscore = reorder(boxscore)    # function 26
        boxstid = reorder(boxstid)
 
        pt1 = np.float32(boxscore)  #
        pt2 = np.float32([[0,0],[700,0],[0,800],[700,800]])
        matrix = cv2.getPerspectiveTransform(pt1,pt2)
        img_boxscore = cv2.warpPerspective(img,matrix,(700,800))
 
        pts1 = np.float32(boxstid)
        pts2 = np.float32([[0,0],[500,0],[0,300],[500,300]])
        matrixS = cv2.getPerspectiveTransform(pts1,pts2)
        img_boxstid = cv2.warpPerspective(img,matrixS,(500,300))
 
        Gray_img_boxscore = cv2.cvtColor(img_boxscore, cv2.COLOR_BGR2GRAY)
        final_boxscore = cv2.threshold(Gray_img_boxscore, 200, 255, cv2.THRESH_BINARY_INV)[1]
 
        Gray_img_boxstid = cv2.cvtColor(img_boxstid, cv2.COLOR_BGR2GRAY)
        final_boxstid = cv2.threshold(Gray_img_boxstid, 200, 255, cv2.THRESH_BINARY_INV)[1]
 
        tick = ["1","2","3","4"]
        answers = []
        score = 0
 
        # --- โหลดไฟล์เฉลย ---
        answer_path = r"C:\Users\man09\Documents\p3 t1\image procersing\Answer.txt" # <== แก้ path นี้ให้ตรงกับเครื่องคุณ
        if not os.path.exists(answer_path):
            messagebox.showerror("Error", f"ไม่พบไฟล์เฉลย: {answer_path}")
            return
 
        with open(answer_path, "r", encoding="utf-8") as f:
            answer_key = f.read().split()
 
        # --- ตรวจคำตอบ --- ฝั่งเเรกของข้อสอบ
        no = 1
        for x in range(64, 780, 21):
            row_vals = []
            for y in range(30, 88, 19):
                box = final_boxscore[x-8:x+11, y-6:y+10]
                total_white = cv2.countNonZero(box)
                row_vals.append(total_white)
                cv2.rectangle(img_boxscore, (y-6, x-8), (y+10, x+11), (255,0,0), 1)
            marked_indices = []
            for i, val in enumerate(row_vals):
                if val > 80:
                    marked_indices.append(i)
            if len(marked_indices) == 1:
                ans = tick[marked_indices[0]]
            elif len(marked_indices) > 1:
                ans = "ติกหลายข้อ"
            else:
                ans = "ไม่ติ๊กเลย"
            answers.append(ans)
            no += 1
 
            # ฝัง 2
        for x in range(64, 379, 21):
            row_vals = []
            for y in range(145,225,20):
                box = final_boxscore[x-8:x+11, y-6:y+10]
                total_white = cv2.countNonZero(box)
                row_vals.append(total_white)
                cv2.rectangle(img_boxscore, (y-6, x-8), (y+10, x+11), (255,0,0), 1)
 
            marked_indices = []
            for i, val in enumerate(row_vals):
                if val > 80:
                    marked_indices.append(i)
            if len(marked_indices) == 1:
                ans = tick[marked_indices[0]]
            elif len(marked_indices) > 1:
                ans = "ติกหลายข้อ"
            else:
                ans = "ไม่ติ๊กเลย"
            answers.append(ans)
            no += 1
 
        # --- ตรวจคะแนน ---
        result_text = ""
        for i, ans in enumerate(answers):
            if i < len(answer_key):
                if ans == answer_key[i]:
                    result = "/"
                    score += 1
                else:
                    result = "0"
                result_text += f"ข้อ {i+1}: ตอบ {ans} เฉลย {answer_key[i]} | {result}\n"
 
        # --- อ่านรหัสนักศึกษา ---
        number = ["0","1","2","3","4","5","6","7","8","9"]
        stuid_number = ""
        for x in range(35 , 500, 48):
            col_vals = []
            for y in range(75 , 300 , 23):
                box = final_boxstid[y-10:y+10 , x-15: x+15]
                total_white = cv2.countNonZero(box)
                col_vals.append(total_white)
 
            marked = [i for i, val in enumerate(col_vals) if val > 200]
            if len(marked) == 1:
                ans = number[marked[0]]
            else:
                ans = " "
            stuid_number += ans
 
        result_text = f"รหัสนักศึกษา: {stuid_number}\nรวมคะแนน: {score}/{len(answer_key)}\n\n" + result_text
 
        # แสดงผลข้อความ
        self.txt_result.delete(1.0, tk.END)
        self.txt_result.insert(tk.END, result_text)
 
        # แสดงรูป processed
        img_disp = cv2.cvtColor(img_boxscore, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_disp)
        img_pil.thumbnail((350, 350))   # ⬅️ ย่อเล็กลง
        img_tk = ImageTk.PhotoImage(img_pil)
        self.lbl_processed.configure(image=img_tk)
        self.lbl_processed.image = img_tk
 
# ------------------- Run -------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ExamCheckerApp(root)
    root.mainloop()
 
 