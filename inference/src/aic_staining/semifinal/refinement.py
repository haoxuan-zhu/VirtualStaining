"""Train-only distillation from explicitly approved, same-split one-to-one models."""
import copy
import torch
from .checkpoint import load_checkpoint
from .configuration import initializer_path
from .contracts import MARKERS, SEED, require, sha256


def approved_checkpoint(spec, config_path, provenance, device='cpu'):
    path = initializer_path(config_path, spec['path'])
    require(sha256(path) == spec['sha256'], 'Refinement checkpoint SHA differs')
    model, metadata = load_checkpoint(path, device)
    source = metadata['provenance']
    require(source.get('phase') == 'direct' and source.get('root_seed') == SEED,
            'Use the registered one-to-one direct model')
    for key in ('train_manifest_sha256', 'validation_manifest_sha256',
                'train_images_sha256', 'val_images_sha256', 'phase_markers', 'validation', 'output'):
        require(source.get(key) == provenance[key], f'Refinement source differs: {key}')
    for key in ('code_sha256', 'configuration_sha256'):
        require(source.get(key) == spec[key], f'Refinement source identity differs: {key}')
    public = source.get('initialization', {})
    require(public.get('kind') == 'public_encoder' and public.get('published_before_submission_opening') is True,
            'Approved source must trace directly to eligible public initialization')
    require(source['validation']['selection'] == 'fixed' and
            all(len(v) == 1 for v in source['validation']['fixed_markers'].values()),
            'Only fixed one-to-one sources are approved')
    return model, metadata


def initialize_refinement(model, config, config_path, provenance):
    spec = config['refinement']['parent']
    parent, metadata = approved_checkpoint(spec, config_path, provenance)
    target = copy.deepcopy(config['model'])
    conditioning = target.pop('feature_conditioning', None)
    if conditioning is not None and 'feature_conditioning' not in metadata['model']:
        require(conditioning == 'multiscale_marker_affine_v1' and metadata['model'] == target,
                'Only the registered zero-initialized marker conditioning may be added')
        expected = {f'feature_conditions.{name}.weight' for name in model.feature_conditions}
        require(all(torch.count_nonzero(p).item() == 0 for p in model.feature_conditions.parameters()),
                'New feature conditioning must start at identity')
        missing, unexpected = model.load_state_dict(parent.state_dict(), strict=False)
        require(set(missing) == expected and not unexpected, 'Unexpected parent transfer mismatch')
    else:
        require(metadata['model'] == config['model'], 'Refinement parent architecture differs')
        model.load_state_dict(parent.state_dict(), strict=True)
    return dict(kind='same_split_one_to_one_refinement', **copy.deepcopy(spec),
                provenance=metadata['provenance'])


def load_teachers(config, config_path, provenance, device):
    return [approved_checkpoint(spec, config_path, provenance, device)[0]
            for spec in config['refinement']['teachers']]


def teacher_loss(outputs, inputs, marker, teachers, sample_weights, bf16):
    # Only invoked on Train batches. Neither teacher is attached to the student.
    with torch.no_grad(), torch.autocast(inputs.device.type, dtype=torch.bfloat16, enabled=bf16):
        prediction = sum(t.forward_train_teacher(inputs, MARKERS.index(marker)).float() for t in teachers) / len(teachers)
    per_image = (outputs['prediction'].float() - prediction).square().flatten(1).mean(1)
    if sample_weights is not None:
        per_image = per_image * torch.as_tensor(sample_weights, device=inputs.device, dtype=torch.float32)
    return per_image.mean()


def stop_reason(refinement, epoch, best_score, best_epoch):
    if epoch >= refinement['no_gain_epochs'] and best_score <= refinement['baseline_score']:
        return 'no_gain_over_parent'
    if best_score > refinement['baseline_score'] and epoch - best_epoch >= refinement['patience_epochs']:
        return 'improvement_plateau'
    return None
