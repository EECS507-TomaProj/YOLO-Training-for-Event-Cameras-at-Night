import os
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from PIL import Image, ImageTk

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class YOLOLabelTool:

    def __init__(self, root):
        self.root = root
        self.root.title("YOLO Bounding Box Label Tool")

        self.image_folder = ""
        self.images = []
        self.index = 0

        self.image = None
        self.tk_image = None

        self.scale = 1.0

        self.boxes = []  # [class_id, x1, y1, x2, y2]
        self.selected = None

        self.class_names = []

        self.start_x = 0
        self.start_y = 0
        self.rect = None

        self.modality_idx = 0

        self.canvas = tk.Canvas(root, bg="black", cursor="cross")
        self.canvas.pack(fill="both", expand=True)

        toolbar = tk.Frame(root)
        toolbar.pack(fill="x")

        tk.Button(toolbar, text="Open Folder", command=self.open_folder).pack(side="left")

        tk.Button(toolbar, text="Prev", command=self.prev_image).pack(side="left")

        tk.Button(toolbar, text="Next", command=self.next_image).pack(side="left")

        tk.Button(toolbar, text="Delete Box", command=self.delete_selected).pack(side="left")

        tk.Button(toolbar, text="Classes", command=self.edit_classes).pack(side="left")

        tk.Button(toolbar, text="Change Modality", command=self.change_Modality).pack(side="left")

        self.status = tk.Label(toolbar, text="")
        self.status.pack(side="right")

        self.canvas.bind("<ButtonPress-1>", self.mouse_down)
        self.canvas.bind("<B1-Motion>", self.mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_up)

        self.canvas.bind("<Button-3>", self.select_box)

        root.bind("<Delete>", lambda e: self.delete_selected())
        root.bind("<Left>", lambda e: self.next_image())
        root.bind("<Right>", lambda e: self.prev_image())
        root.bind("<Up>", lambda e: self.change_Modality())
        root.bind("<Down>", lambda e: self.change_Modality(False))

        root.bind("<a>", lambda e: self.next_image())
        root.bind("<d>", lambda e: self.prev_image())
        root.bind("<w>", lambda e: self.change_Modality())
        root.bind("<s>", lambda e: self.change_Modality(False))

    def edit_classes(self):
        text = simpledialog.askstring(
            "Classes",
            "Enter class names separated by commas:",
            initialvalue=",".join(self.class_names)
        )

        if text:
            self.class_names = [c.strip() for c in text.split(",") if c.strip()]

            if self.image_folder:
                with open(os.path.join(self.image_folder, "classes.txt"), "w") as f:
                    f.write("\n".join(self.class_names))

    def open_folder(self):
        folder = filedialog.askdirectory()

        if not folder:
            return

        self.image_folder = folder

        class_file = os.path.join(folder, "classes.txt")

        if os.path.exists(class_file):
            with open(class_file) as f:
                self.class_names = [x.strip() for x in f.readlines()]

        self.images = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ])

        if not self.images:
            messagebox.showerror("Error", "No images found.")
            return

        self.index = 0
        self.load_image()

    def image_path(self):
        return os.path.join(self.image_folder, self.images[self.index])

    def label_path(self):
        img = self.images[self.index]
        if self.modality_idx == 0:
            label_folder = (((self.image_folder).replace("Event_Data", "Labels_RGB")).replace("RGB_Data", "Labels_RGB")).replace("Thermal_Image_Data", "Labels_RGB")
        elif self.modality_idx == 1:
            label_folder = (((self.image_folder).replace("Event_Data", "Labels_Thermal")).replace("RGB_Data", "Labels_Thermal")).replace("Thermal_Image_Data", "Labels_Thermal")
        elif self.modality_idx == 2:
            label_folder = (((self.image_folder).replace("Event_Data", "Labels_Event")).replace("RGB_Data", "Labels_Event")).replace("Thermal_Image_Data", "Labels_Event")
        label_base = os.path.splitext(img)[0] #(((os.path.splitext(img)[0]).replace("event_", "rgbte_")).replace("rgb_", "rgbte_")).replace("thermal_", "rgbte_")
        return os.path.join(
            label_folder,
            label_base + ".txt"
        )

    def load_image(self):

        self.image = Image.open(self.image_path())

        w, h = self.image.size

        max_w = 1300
        max_h = 800

        self.scale = min(max_w / w, max_h / h, 1)

        disp = self.image.resize(
            (int(w * self.scale), int(h * self.scale))
        )

        self.tk_image = ImageTk.PhotoImage(disp)

        self.canvas.config(width=disp.width, height=disp.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)

        self.load_labels()
        self.draw_boxes()

        check_path = (self.label_path()).replace("Labels", "Checkmark")
        # If it exists
        if os.path.exists(check_path):
            self.status.config(
                text=f"Use----{self.index+1}/{len(self.images)} : {self.images[self.index]}"
                )
        else:
            self.status.config(
                        text=f"Not Use----{self.index+1}/{len(self.images)} : {self.images[self.index]}"
                    )

    def draw_boxes(self):

        for i, box in enumerate(self.boxes):

            cid, x1, y1, x2, y2 = box

            color = "red"

            if i == self.selected:
                color = "lime"

            self.canvas.create_rectangle(
                x1*self.scale,
                y1*self.scale,
                x2*self.scale,
                y2*self.scale,
                outline=color,
                width=2
            )

            label = str(cid)

            if cid < len(self.class_names):
                label = self.class_names[cid]

            self.canvas.create_text(
                x1*self.scale+4,
                y1*self.scale+10,
                text=label,
                fill=color,
                anchor="w"
            )

    def load_labels(self):

        self.boxes = []

        path = self.label_path()

        if not os.path.exists(path):
            return

        w, h = self.image.size

        with open(path) as f:

            for line in f:

                c, xc, yc, bw, bh = map(float, line.split())

                x1 = (xc - bw/2) * w
                y1 = (yc - bh/2) * h
                x2 = (xc + bw/2) * w
                y2 = (yc + bh/2) * h

                self.boxes.append([
                    int(c),
                    x1,
                    y1,
                    x2,
                    y2
                ])

    def save_labels(self):

        w, h = self.image.size

        with open(self.label_path(), "w") as f:

            for c, x1, y1, x2, y2 in self.boxes:

                xc = ((x1+x2)/2)/w
                yc = ((y1+y2)/2)/h
                bw = abs(x2-x1)/w
                bh = abs(y2-y1)/h

                f.write(
                    f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"
                )

    def mouse_down(self, event):

        self.start_x = event.x/self.scale
        self.start_y = event.y/self.scale

        if self.rect:
            self.canvas.delete(self.rect)

    def mouse_drag(self, event):

        if self.rect:
            self.canvas.delete(self.rect)

        self.rect = self.canvas.create_rectangle(
            self.start_x*self.scale,
            self.start_y*self.scale,
            event.x,
            event.y,
            outline="yellow"
        )

    def mouse_up(self, event):

        if self.rect:
            self.canvas.delete(self.rect)

        x2 = event.x/self.scale
        y2 = event.y/self.scale

        x1 = min(self.start_x, x2)
        y1 = min(self.start_y, y2)

        x2 = max(self.start_x, x2)
        y2 = max(self.start_y, y2)

        if abs(x2-x1) < 5 or abs(y2-y1) < 5:
            return

        if self.class_names:
            prompt = "\n".join(
                f"{i}: {c}"
                for i, c in enumerate(self.class_names)
            )
        else:
            prompt = "Class ID"

        # cid = simpledialog.askinteger(
        #     "Class",
        #     prompt,
        #     minvalue=0
        # )

        # if cid is None:
        #     return
        
        cid = 0

        self.boxes.append([cid, x1, y1, x2, y2])

        self.save_labels()

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)
        self.draw_boxes()

    def select_box(self, event):

        x = event.x/self.scale
        y = event.y/self.scale

        self.selected = None

        for i, (_, x1, y1, x2, y2) in enumerate(self.boxes):

            if x1 <= x <= x2 and y1 <= y <= y2:
                self.selected = i
                break

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)
        self.draw_boxes()

    def delete_selected(self):

        if self.selected is None:
            return

        del self.boxes[self.selected]
        self.selected = None

        self.save_labels()

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)
        self.draw_boxes()

    def next_image(self):

        if not self.images:
            return

        self.save_labels()

        self.index = min(self.index+1, len(self.images)-1)

        self.load_image()

    def prev_image(self):

        if not self.images:
            return

        self.save_labels()

        self.index = max(self.index-1, 0)

        self.load_image()

    def change_Modality(self, isUp = True):

        if isUp:
            self.modality_idx = (self.modality_idx + 1) % 3
        else: # not up
            self.modality_idx = (self.modality_idx - 1) % 3

        # RGB modality
        if self.modality_idx == 0:
            self.image_folder = (self.image_folder).replace("Event_Data", "RGB_Data").replace("RGB_Data", "RGB_Data").replace("Thermal_Image_Data", "RGB_Data")

        # Thermal modality
        elif self.modality_idx == 1:
            self.image_folder = (self.image_folder).replace("Event_Data", "Thermal_Image_Data").replace("RGB_Data", "Thermal_Image_Data").replace("Thermal_Image_Data", "Thermal_Image_Data")

        # Event modality
        else:
            self.image_folder = (self.image_folder).replace("Event_Data", "Event_Data").replace("RGB_Data", "Event_Data").replace("Thermal_Image_Data", "Event_Data")

        folder = self.image_folder

        class_file = os.path.join(folder, "classes.txt")

        if os.path.exists(class_file):
            with open(class_file) as f:
                self.class_names = [x.strip() for x in f.readlines()]

        self.images = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ])

        if not self.images:
            messagebox.showerror("Error", "No images found.")
            return

        #self.index = 0
        self.load_image()

    # def check_Mark(self):

    #     check_path = (self.label_path()).replace("Labels", "Checkmark")

    #     # If it exists
    #     if os.path.exists(check_path):
    #         os.remove(check_path) # Delete file
    #         self.status.config(
    #                     text=f"Not Use----{self.index+1}/{len(self.images)} : {self.images[self.index]}"
    #                 )
    #     else:
    #         with open(check_path, "w") as f:
    #             pass
    #         self.status.config(
    #             text=f"Use----{self.index+1}/{len(self.images)} : {self.images[self.index]}"
    #             )



root = tk.Tk()
app = YOLOLabelTool(root)
root.mainloop()