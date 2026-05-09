import cv2
with open('coco_dataset.txt') as f:
    for line in f:
        path = line.strip()
        img = cv2.imread(path)
        ok = img is not None
        print(f'{path}: {"OK" if ok else "FAIL"}')
        if ok:
            print(f'  shape={img.shape}')
        break
