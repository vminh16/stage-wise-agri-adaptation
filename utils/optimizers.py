from torch import optim
from torch.optim.lr_scheduler import _LRScheduler
import torch
import torch.nn as nn
import numpy as np

"""
partially borrowed from: https://github.com/linzhiqiu/cross_modal_adaptation/blob/main/engine/optimizer/scheduler.py
"""


def lock_text_tower(model):

    for m in [model.transformer, model.token_embedding, model.positional_embedding, model.ln_final, model.text_projection]:
        if type(m) is nn.Parameter:
            m.requires_grad = False
        else:
            for p in m.parameters():
                p.requires_grad = False


def set_optimizer(args, params, train_loader):

    optimizer = get_optimizer(params, optim_type=args.optim, wd=args.wd)
    # check if train_loader is tuple
    if isinstance(train_loader, tuple):
        # total_iter = len(train_loader[-1]) * args.epochs # this is for various mixing methods
        total_iter = len(train_loader[0]) * args.epochs # this is for various mixing methods
    else:
        total_iter = len(train_loader) * args.epochs
    base_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iter, eta_min=1e-9)
    warmup_lr = 1e-5 if args.lr_backbone > 5e-5 else 1e-6
    scheduler = get_warmup_scheduler(optimizer=optimizer, scheduler=base_scheduler, warmup_iter=50, warmup_lr=warmup_lr)

    return optimizer, scheduler, total_iter


def set_params(args, model, classifier_head, logger, dataset_classifier_head=None):

    params_classifier = [{'params': classifier_head.parameters(), 'lr': args.lr_classifier}]
    params_visual = [{'params': model.visual.parameters(), 'lr': args.lr_backbone}]
    # params_transformer = [{'params': model.transformer.parameters(), 'lr': args.lr_backbone}]
    if dataset_classifier_head is not None:
        params_dataset_classifier = [{'params': dataset_classifier_head.parameters(), 'lr': args.lr_classifier}]

    if args.method == "zeroshot":
        logger.info('zeroshot only.')
        for param in model.parameters():
            param.requires_grad = False
        params = params_classifier # place holder
        logit_scale = torch.tensor([4.60517]).to(device=args.device)

    elif args.method == "probing" or args.method == "REAL-Linear" or args.method == "CMLP":
        logger.info('Freezing the visual encoder.')
        for param in model.parameters():
            param.requires_grad = False
        params = params_classifier
        logit_scale = torch.tensor([4.60517]).to(device=args.device)
        # 4.60517 = np.log(100) = np.log(1 / 0.01), 0.01 is the temperature

    elif args.method == "finetune" or args.method == "finetune-multitask" or \
        args.method == "finetune-mixed" or args.method == "dataset-cls" or \
        args.method == "mixup" or args.method == "mixup-fs" or \
        args.method == "cutmix" or args.method == "cutmix-fs" or args.method == "resizemix" or \
        args.method == "saliencymix" or args.method == "attentivemix" or \
        args.method == "CMO" or args.method == "fixmatch":

        logger.info('Training the visual encoder and linear head.')

        for param in model.parameters():
            param.requires_grad = True

        lock_text_tower(model)
        params = params_classifier + params_visual
        # params = params_visual # for ablating stage 2 with frozen classifier

        if args.method == "finetune-multitask":
            params = params + params_dataset_classifier

        logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / args.temperature)) # ln(1/0.07)=2.65926
        params.append({'params': [logit_scale], 'lr': args.lr_classifier})

    elif args.method == "FLYP":
        logger.info('Training the visual encoder and text encoder.')

        for param in model.parameters():
            param.requires_grad = True

        if args.locked_text:
            logger.info('Freezing the text encoder.')
            # from REACT's lock_text_tower()
            lock_text_tower(model)
            # params = params_visual
        """
        # check if the model.visual.proj and model.text_projection are in the params
        for name, param in model.named_parameters():
            print(name)
        """

        if args.lr_projector is None:
            args.lr_projector = args.lr_backbone

        # here we first set the projectors to be frozen to exclude them from the params list
        model.visual.proj.requires_grad = False
        model.text_projection.requires_grad = False

        total_params = list(model.parameters())
        params_list = [p for p in total_params if p.requires_grad]
        params = [{'params': params_list, 'lr': args.lr_backbone}]

        # set a different learning rate for the model.visual.proj and model.text_projection
        model.visual.proj.requires_grad = True
        model.text_projection.requires_grad = True
        params_visual_proj = {'params': [model.visual.proj], 'lr': args.lr_projector}
        params.append(params_visual_proj)
        params_text_proj = {'params': [model.text_projection], 'lr': args.lr_projector}
        params.append(params_text_proj)

        logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / args.temperature)) # ln(1/0.07)=2.65926
        params.append({'params': [logit_scale], 'lr': args.lr_classifier})

    else:
        raise NotImplementedError(f'Method {args.method} not implemented.')

    args.logit_scale = logit_scale

    return params, logit_scale



def get_optimizer(params, optim_type, wd,):
    if optim_type == 'SGD':
        # return optim.SGD(params, lr=lr, momentum = 0.9, weight_decay=wd)
        for param in params:
            param['momentum'] = 0.9
            param['weight_decay'] = wd
        return optim.SGD(params)

    elif optim_type == 'AdamW':
        # return optim.AdamW(params, lr=lr, betas=(0.9,0.999), weight_decay=wd)
        # return optim.AdamW(params, betas=(0.9,0.999), weight_decay=wd)

        for param in params:
            param['betas'] = (0.9,0.999)
            param['weight_decay'] = wd
        return optim.AdamW(params)

    elif optim_type == 'Muon':
        for group in params:
            is_backbone = group.get('is_backbone', False)
            group['use_muon'] = is_backbone
            group['momentum'] = 0.95
            group['weight_decay'] = wd
            group['ns_steps'] = 5
            group['nesterov'] = True
            group['adamw_betas'] = (0.9, 0.999)
        return Muon(params)

def get_warmup_scheduler(optimizer, scheduler, warmup_iter = 50, warmup_lr = 1e-6):
    return LinearWarmupScheduler(
        optimizer=optimizer,
        successor=scheduler,
        warmup_epoch=warmup_iter,
        min_lr=warmup_lr
    )



class _BaseWarmupScheduler(_LRScheduler):

    def __init__(
        self,
        optimizer,
        successor,
        warmup_epoch,
        last_epoch=-1,
        verbose=False
    ):
        self.successor = successor
        self.warmup_epoch = warmup_epoch
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        raise NotImplementedError

    def step(self, epoch=None):
        if self.last_epoch >= self.warmup_epoch:
            self.successor.step(epoch)
            self._last_lr = self.successor.get_last_lr()
        else:
            super().step(epoch)


class LinearWarmupScheduler(_BaseWarmupScheduler):

    def __init__(
        self,
        optimizer,
        successor,
        warmup_epoch,
        min_lr,
        last_epoch=-1,
        verbose=False
    ):
        self.min_lr = min_lr
        super().__init__(
            optimizer, successor, warmup_epoch, last_epoch, verbose
        )

    def get_lr(self):
        if self.last_epoch >= self.warmup_epoch:
            return self.successor.get_last_lr()
        if self.last_epoch == 0:
            return [self.min_lr for _ in self.base_lrs]
        return [
            lr * self.last_epoch / self.warmup_epoch for lr in self.base_lrs
        ]


def zeropower_via_newtonschulz5(G, steps: int):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Using float32 for maximum hardware compatibility and speed on older GPUs (like RTX 2050)
    X = G.to(dtype=torch.float32)
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(dtype=G.dtype)


def muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    """Update SGD-momentum out-of-place and orthogonalize via Newton-Schulz."""
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp(momentum, beta) if nesterov else momentum.clone()
    if update.ndim > 2:
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1))**0.5
    return update


class Muon(torch.optim.Optimizer):
    """
    Muon optimizer (MomentUm Orthogonalized by Newton-schulz)
    with integrated AdamW fallback for 1D parameters, embeddings, and biases.
    """
    def __init__(self, params, lr=1e-4, momentum=0.95, ns_steps=5, weight_decay=1e-2, nesterov=True, adamw_betas=(0.9, 0.999)):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps, weight_decay=weight_decay, nesterov=nesterov, adamw_betas=adamw_betas)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum_coeff = group['momentum']
            ns_steps = group['ns_steps']
            weight_decay = group['weight_decay']
            nesterov = group['nesterov']
            beta1, beta2 = group['adamw_betas']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]
                
                # Apply Muon ONLY to 2D/4D weights (excluding biases and 1D norms)
                if group.get('use_muon', False) and p.ndim >= 2:
                    # --- Muon Step ---
                    if 'momentum_buffer' not in state:
                        state['momentum_buffer'] = torch.zeros_like(grad)
                    
                    buf = state['momentum_buffer']
                    
                    # Weight decay
                    if weight_decay > 0:
                        p.mul_(1 - lr * weight_decay)
                        
                    # Calculate Muon update
                    update = muon_update(grad, buf, beta=momentum_coeff, ns_steps=ns_steps, nesterov=nesterov)
                    
                    if p.ndim == 4:
                        update = update.view(p.shape)
                        
                    p.add_(update, alpha=-lr)
                else:
                    # --- AdamW Fallback Step ---
                    if 'exp_avg' not in state:
                        state['exp_avg'] = torch.zeros_like(p)
                        state['exp_avg_sq'] = torch.zeros_like(p)
                        state['step'] = 0
                        
                    exp_avg = state['exp_avg']
                    exp_avg_sq = state['exp_avg_sq']
                    state['step'] += 1
                    
                    # Weight decay
                    if weight_decay > 0:
                        p.mul_(1 - lr * weight_decay)
                        
                    bias_correction1 = 1 - beta1 ** state['step']
                    bias_correction2 = 1 - beta2 ** state['step']
                    
                    # Decay running averages
                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    
                    denom = (exp_avg_sq.sqrt() / np.sqrt(bias_correction2)).add_(1e-8)
                    step_size = lr / bias_correction1
                    
                    p.addcdiv_(exp_avg, denom, value=-step_size)
                    
        return loss


