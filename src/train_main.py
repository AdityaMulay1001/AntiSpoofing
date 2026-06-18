import re
import os
import torch
from torch import optim
from torch.nn import CrossEntropyLoss, MSELoss
from tqdm import tqdm
from tensorboardX import SummaryWriter

from src.model_lib.MultiFTNet import MultiFTNet
from src.data_io.dataset_loader import get_train_loader


class TrainMain:
    def __init__(self, conf):
        self.conf             = conf
        self.board_loss_every = conf.board_loss_every
        self.save_every       = conf.save_every
        self.step             = 0
        self.start_epoch      = 0
        self.train_loader     = get_train_loader(self.conf)

    def train_model(self):
        self._init_model_param()
        self._train_stage()

    def _init_model_param(self):
        self.cls_criterion = CrossEntropyLoss()
        self.ft_criterion  = MSELoss()
        self.model         = self._define_network()
        self.optimizer     = optim.SGD(
            self.model.parameters(),
            lr=self.conf.lr,
            weight_decay=5e-4,
            momentum=self.conf.momentum)
        self.schedule_lr = optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            self.conf.milestones,
            self.conf.gamma,
            self.start_epoch - 1)
        print("lr: ",         self.conf.lr)
        print("epochs: ",     self.conf.epochs)
        print("milestones: ", self.conf.milestones)

    def _train_stage(self):
        self.writer = SummaryWriter(self.conf.log_path)
        print(f"[INFO] TensorBoard → {self.conf.log_path}")

        for e in range(self.start_epoch, self.conf.epochs):
            print(f"\n── Epoch {e+1}/{self.conf.epochs} ──")
            self.model.train()

            running_loss     = 0.0
            running_loss_cls = 0.0
            running_loss_ft  = 0.0

            for imgs, labels in tqdm(self.train_loader, desc=f"Epoch {e+1}"):
                loss, acc, loss_cls, loss_ft = self._train_batch_data(imgs, labels)
                running_loss     += loss
                running_loss_cls += loss_cls
                running_loss_ft  += loss_ft
                self.step        += 1

                if self.step % self.board_loss_every == 0:
                    self.writer.add_scalar('Loss/total', loss,     self.step)
                    self.writer.add_scalar('Loss/cls',   loss_cls, self.step)
                    self.writer.add_scalar('Loss/ft',    loss_ft,  self.step)
                    lr_now = self.optimizer.param_groups[0]['lr']
                    print(f"  step {self.step} | loss {loss:.4f} "
                          f"| cls {loss_cls:.4f} | ft {loss_ft:.4f} | lr {lr_now:.6f}")

            self.schedule_lr.step()

            if (e + 1) % self.save_every == 0:
                self._save_state(e + 1)

        print("\n✅ Training complete!")
        self.writer.close()

    def _train_batch_data(self, imgs, labels):
        self.optimizer.zero_grad()

        labels = labels.to(self.conf.device)
        # imgs is a list: [image_tensor, ft_tensor]
        embeddings, feature_map = self.model.forward(imgs[0].to(self.conf.device))

        loss_cls = self.cls_criterion(embeddings, labels)
        loss_ft  = self.ft_criterion(feature_map, imgs[1].to(self.conf.device))
        loss     = loss_cls + loss_ft * self.conf.ft_weight

        loss.backward()
        self.optimizer.step()

        # accuracy
        _, predicted = torch.max(embeddings, 1)
        acc = (predicted == labels).float().mean().item()

        return loss.item(), acc, loss_cls.item(), loss_ft.item()

    def _define_network(self):
        param = {
            'num_classes':    self.conf.num_classes,
            'img_channel':    self.conf.img_channel,
            'embedding_size': self.conf.embedding_size,
            'conv6_kernel':   self.conf.kernel_size
        }
        model = MultiFTNet(**param).to(self.conf.device)

        # Only wrap in DataParallel if we actually have GPUs
        if self.conf.devices:
            model = torch.nn.DataParallel(model, self.conf.devices)

        model.to(self.conf.device)
        return model

    def _save_state(self, epoch):
        os.makedirs(self.conf.model_path, exist_ok=True)
        save_path = os.path.join(
            self.conf.model_path,
            f'{self.conf.job_name}_epoch_{epoch}_step_{self.step}.pth'
        )
        # unwrap DataParallel if needed
        state_dict = (self.model.module.state_dict()
                      if hasattr(self.model, 'module')
                      else self.model.state_dict())
        torch.save(state_dict, save_path)
        print(f"  ✅ Saved → {save_path}")