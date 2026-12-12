from skimage import data
from PIL import Image

Image.fromarray(data.camera()).save("images/camera.pgm")
Image.fromarray(data.brick()).save("images/brick.pgm")
#convert RGB pictures into grayscale
Image.fromarray(data.chelsea()).convert("L").save("images/chelsea.pgm")