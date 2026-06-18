import cv2
import torch
import numpy as np
from torchvision import datasets


def opencv_loader(path):
    img = cv2.imread(path)
    return img


class DatasetFolderFT(datasets.ImageFolder):
    def __init__(self, root, transform=None, target_transform=None,
                 ft_width=10, ft_height=10, loader=opencv_loader):
        super(DatasetFolderFT, self).__init__(root, transform, target_transform, loader)
        self.root = root
        self.ft_width = ft_width
        self.ft_height = ft_height

    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)

        if sample is None:
            print('image is None --> ', path)
            # return a blank sample so training doesn't crash
            sample = np.zeros((80, 80, 3), dtype=np.uint8)

        # generate Fourier transform image
        ft_sample = generate_FT(sample)

        ft_sample = cv2.resize(ft_sample, (self.ft_width, self.ft_height))
        ft_sample = torch.from_numpy(ft_sample).float()
        ft_sample = torch.unsqueeze(ft_sample, 0)

        if self.transform is not None:
            try:
                sample = self.transform(sample)
            except Exception as err:
                print('Error Occurred: %s' % err, path)
                # return zeros tensor so batch doesn't break
                sample = torch.zeros((3, 80, 80), dtype=torch.float32)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return [sample, ft_sample], target


def generate_FT(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(image)                       # ← was missing: compute FFT first
    fshift = np.fft.fftshift(f)
    fimg = np.log(np.abs(fshift) + 1)
    maxx = fimg.max()
    minn = fimg.min()
    fimg = (fimg - minn + 1) / (maxx - minn + 1)
    return fimg
