export type Section = 'world' | 'see' | 'process' | 'act' | 'inspect'
export interface Box { id: string; x: number; y: number; w: number; h: number; title: string[]; type: string; description: string[]; colour?: string; store?: boolean; muted?: boolean }
export interface Boundary { x: number; y: number; w: number; h: number; label: string; muted?: boolean }
export interface Relationship { path: string; label: string[]; x: number; y: number; dashed?: boolean }
export interface Graph { boxes: Box[]; boundaries: Boundary[]; edges: Relationship[] }
const box = (id: string, x: number, y: number, w: number, h: number, title: string[], type: string, description: string[], colour?: string): Box => ({ id, x, y, w, h, title, type, description, colour })
const edge = (path: string, label: string[], x: number, y: number, dashed = false): Relationship => ({ path, label, x, y, dashed })
export const sections = {
  world: { owners: ['honey-factory'], colour: '#e6b85c', title: 'Honey Factory', scope: 'Component view · Java / Fabric application', takeaway: 'A recipe chooses the parts in a scene. The game runs the simulation and captures RGB and masks.', target: [35, 170, 250, 115] },
  see: { owners: ['fly-vision'], colour: '#8fcbb7', title: 'Inside the fly eye', scope: 'Module view · fly-vision / Python', takeaway: 'The camera supplies viewing rays. The eye samples those rays and estimates receptor responses.', target: [390, 95, 160, 100] },
  process: { owners: ['fly-brain'], colour: '#c4a0ed', title: 'Inside the connectome model', scope: 'Module view · fly-brain / Python + JAX', takeaway: 'The cell selections define the wiring. The model specifies which cells receive input and how activity reaches the readout.', target: [610, 95, 160, 100] },
  act: { owners: ['fly-brain'], colour: '#91c7e6', title: 'Inside the navigation policy', scope: 'Module view · fly-brain / Python', takeaway: 'The modular policy feeds predictions to a navigator. The end-to-end policy predicts commands from its inputs.', target: [500, 270, 170, 100] },
  inspect: { owners: ['honey-factory-tools', 'fly-brain'], colour: '#d4c5a7', title: 'Inspection and evaluation tools', scope: 'Component view · inspector server + evaluation CLI', takeaway: 'The browser shows recorded scenes and replays. The scoring tools compare predictions with their labels.', target: [845, 45, 225, 110] },
} as const
export const details: Record<Section, Graph> = {
  world: {
    boundaries: [{ x: 15, y: 5, w: 795, h: 435, label: 'Honey Factory  [Container: Java / Fabric]' }],
    boxes: [
      box('recipe', 40, 65, 220, 105, ['SceneRecipe'], 'Object: Java builder', ['Edits a preset; composes', 'lighting, base and layout parts']),
      box('parts', 335, 65, 220, 105, ['LayoutPart'], 'Interface: Java', ['Clutter, hiding structures, …', 'Each part owns its random stream']),
      box('spec', 40, 310, 220, 105, ['SceneSpec'], 'Immutable value object: Java', ['Snapshot of scene settings', 'Base + parts + sight + lighting']),
      box('generator', 335, 310, 220, 105, ['RecipeGenerator'], 'Component: Java', ['Resolves settings and seeds', 'into a scene plan and viewpoints']),
      box('runtime', 590, 220, 195, 115, ['EnvironmentRuntime'], 'Component: Java / Fabric', ['Reset · step · observe', 'Shared by generation and replay']),
      box('capture', 590, 65, 195, 105, ['CaptureService'], 'Component: Java / OpenGL', ['Frozen-tick RGB capture', 'Visible / unoccluded masks']),
      box('writer', 590, 355, 195, 75, ['DatasetWriter'], 'Component: Java', ['Persists capture + scene records']),
      { ...box('dataset', 855, 275, 225, 120, ['Dataset artifacts'], 'Container: filesystem', ['RGB, masks, scene records', 'Seeds + layout hashes + labels']), store: true },
    ],
    edges: [
      edge('M260 110 H335', ['composes'], 298, 96),
      edge('M150 170 V310', ['builds an immutable', 'specification'], 150, 225),
      edge('M260 363 H335', ['configures'], 298, 347),
      edge('M555 363 H570 V278 H590', ['resets / observes'], 465, 287),
      edge('M688 220 V170', ['requests capture'], 688, 198),
      edge('M688 335 V355', ['capture results'], 688, 349),
      edge('M785 393 H820 V335 H855', ['writes RGB / masks', '+ scene records'], 935, 245),
    ],
  },
  see: {
    boundaries: [{ x: 15, y: 5, w: 1070, h: 435, label: 'fly-vision  [Python module inside the agent / experiment application]' }],
    boxes: [
      box('projection', 55, 50, 245, 100, ['Projection'], 'Protocol: Python', ['EquirectSpec / PerspectiveSpec', 'Pixel rays and solid angles']),
      box('lattice', 430, 50, 245, 100, ['Lattice'], 'Value object: NumPy', ['Receptor directions + subtypes', 'Sampling geometry for both eyes']),
      box('spectral', 800, 50, 245, 100, ['SpectralModel'], 'Object: Python / NumPy', ['Pigment response from linear RGB', 'Selectable spectral configuration']),
      box('eye', 430, 225, 245, 105, ['FlyEye'], 'Facade object: Python', ['sample(panorama, mask?)', 'Composes the eye implementation']),
      box('rgb', 55, 235, 245, 100, ['Panorama'], 'Input: RGB array', ['Perspective or panoramic image', 'Converted to linear light']),
      box('frame', 800, 235, 245, 110, ['FlyFrame / FlyLabels'], 'Separate value objects: Python', ['Frame: N × 3 receptor activations', 'Labels: optional mask coverage']),
      box('sampling', 430, 365, 245, 70, ['SamplingMatrix'], 'Cached sparse array: SciPy CSR', ['Angular pooling: W × linear RGB']),
    ],
    edges: [
      edge('M430 250 H355 V100 H300', ['depends on projection geometry'], 345, 182),
      edge('M552 225 V150', ['owns lattice'], 552, 190),
      edge('M675 250 H735 V100 H800', ['uses receptor response'], 744, 184),
      edge('M300 285 H430', ['supplies RGB'], 365, 269),
      edge('M675 285 H800', ['returns'], 737, 269),
      edge('M552 330 V365', ['reuses'], 609, 353),
    ],
  },
  process: {
    boundaries: [{ x: 15, y: 5, w: 1070, h: 435, label: 'Connectome implementation  [Python module / JAX execution]' }],
    boxes: [
      box('graph', 35, 180, 190, 110, ['ConnectomeGraph'], 'Data object: NumPy', ['Neuron IDs + directed edges', 'Measured synapse counts']),
      box('components', 275, 50, 240, 105, ['ComponentSpec', '+ ComponentResolver'], 'Objects: Python', ['Named selectors → exact neuron IDs']),
      box('network', 275, 310, 240, 105, ['BrainNetwork'], 'Immutable object: Python', ['Components + EdgePolicy', 'Overlapping graph views allowed']),
      box('spec', 580, 310, 235, 105, ['BrainModelSpec'], 'Immutable value object: Python', ['Network + input ports + output head', 'Dynamics + parameter policy']),
      box('compiler', 580, 50, 235, 105, ['BrainCompiler'], 'Compiler object: Python', ['Validates IDs and ports', 'Builds sparse JAX topology arrays']),
      box('compiled', 865, 165, 205, 115, ['CompiledBrain'], 'Executable object: Python / JAX', ['step(parameters, state, inputs)', 'run(...) for temporal sequences']),
      box('state', 865, 340, 205, 80, ['BrainParameters / BrainState'], 'Separate array structures: JAX', ['Learned values / changing activity']),
    ],
    edges: [
      edge('M395 155 V310', ['resolves components', 'for this graph'], 395, 225),
      edge('M225 235 H247 V363 H275', ['provides anatomy'], 135, 329),
      edge('M515 363 H580', ['supplies', 'network'], 548, 337),
      edge('M698 310 V155', ['compiled by'], 698, 235),
      edge('M815 103 H968 V165', ['creates'], 958, 130),
      edge('M968 280 V340', ['consumes / returns state'], 968, 314),
    ],
  },
  act: {
    boundaries: [
      { x: 15, y: 5, w: 1070, h: 435, label: 'Navigation  [Python module inside the agent application]' },
      { x: 40, y: 65, w: 635, h: 340, label: 'ModularPolicy  [Composite object: Python]' },
    ],
    boxes: [
      box('perception', 65, 130, 245, 110, ['Perception'], 'Protocol: Python', ['Oracle / CNN / connectome', 'Composite: honey + clearance']),
      box('controller', 400, 130, 245, 110, ['Controller'], 'Protocol: Python', ['RuleNavigator implementation', 'Ordered behaviours choose a command']),
      box('observation', 65, 315, 245, 70, ['Observation'], 'Value object: Python', ['Frame + body senses']),
      box('command', 400, 315, 245, 70, ['Command'], 'Value object: Python', ['Forward input + turn rate']),
      box('policy', 775, 65, 280, 105, ['Policy'], 'Protocol: Python', ['reset() / step(Observation)', 'The live episode drives this contract']),
      box('endtoend', 775, 305, 280, 105, ['EndToEndPolicy'], 'Object: Python', ['Encoder + learned agent', 'Model produces actions directly']),
    ],
    edges: [
      edge('M310 185 H400', ['Percept'], 355, 171),
      edge('M188 315 V240', ['supplies frame + senses'], 188, 282),
      edge('M523 240 V315', ['returns'], 523, 282),
      edge('M675 115 H775', ['implements'], 726, 101, true),
      edge('M915 305 V170', ['implements'], 915, 237, true),
    ],
  },
  inspect: {
    boundaries: [{ x: 20, y: 5, w: 665, h: 280, label: 'Inspector server  [Container: Python / local HTTP]' }],
    boxes: [
      box('catalog', 55, 60, 235, 105, ['Catalog'], 'Component: Python', ['Indexes dataset records', 'Validates file integrity']),
      box('inspector', 410, 60, 235, 105, ['Inspector'], 'Component: Python', ['Serves validated images + records', 'Coordinates selection and reviews']),
      box('reviews', 410, 200, 235, 70, ['ReviewStore'], 'Component: Python', ['Records structured review decisions']),
      box('browser', 820, 60, 250, 105, ['Inspector UI'], 'Container: browser / JavaScript', ['Filters, overlays and zoom', 'Read-only images + review controls']),
      { ...box('datasets', 55, 330, 235, 105, ['Datasets'], 'Container: filesystem', ['RGB + masks + records', 'Versioned manifests']), store: true },
      box('scorer', 410, 330, 235, 105, ['Evaluation CLI'], 'Container: Python / NumPy', ['Shared score_perception function', 'Same frame rules for every model']),
      { ...box('runs', 820, 330, 250, 105, ['Experiment runs'], 'Container: filesystem', ['Predictions / reports / checkpoints', 'Config + revision + input hashes']), store: true },
    ],
    edges: [
      edge('M410 113 H290', ['queries records'], 350, 98),
      edge('M528 165 V200', ['records reviews'], 603, 190),
      edge('M820 113 H645', ['requests data / reviews', 'HTTP / JSON'], 735, 81),
      edge('M173 330 V165', ['supplies records + images'], 173, 256),
      edge('M410 383 H290', ['reads labels'], 350, 368),
      edge('M645 383 H820', ['reads predictions', 'writes reports'], 734, 355),
    ],
  },
}
export const system: Graph = {
  boundaries: [
    { x: 15, y: 5, w: 1070, h: 440, label: 'MineSophila  [Software system]' },
    { x: 370, y: 35, w: 420, h: 355, label: 'Agent / experiments  [Container: Python / JAX]' },
  ],
  boxes: [
    box('world', 35, 170, 250, 115, ['Minecraft + Honey Factory'], 'Container: Java / Fabric', ['Generate scenes; render RGB / masks', 'Apply motor commands; advance ticks'], '#e6b85c'),
    box('see', 390, 95, 160, 100, ['Fly Eye'], 'Module: Python / NumPy', ['RGB → receptor samples', 'FlyEye'], '#8fcbb7'),
    box('process', 610, 95, 160, 100, ['Perception Models'], 'Module: Python / JAX', ['CNN or connectome', 'Presence / direction'], '#c4a0ed'),
    box('act', 500, 270, 170, 100, ['Navigation Policy'], 'Module: Python', ['Modular or end-to-end', 'Policy contract'], '#91c7e6'),
    box('inspect', 845, 45, 225, 110, ['Inspector server'], 'Container: Python / HTTP', ['Catalog + integrity validation', 'Dataset inspection + reviews'], '#d4c5a7'),
    box('browser', 845, 225, 225, 90, ['Inspector UI'], 'Container: browser / JavaScript', ['Filters, overlays and zoom'], '#d4c5a7'),
    { ...box('artifacts', 845, 345, 225, 95, ['Recorded artifacts'], 'Container: filesystem', ['Datasets, runs, models, reports'], '#d4c5a7'), store: true },
  ],
  edges: [
    edge('M285 195 H330 V145 H390', ['RGB / senses', 'local TCP'], 335, 122),
    edge('M550 145 H610', ['samples'], 580, 130),
    edge('M690 195 V230 H585 V270', ['Percept'], 672, 250),
    edge('M500 320 H160 V285', ['reset / motor commands · local TCP'], 300, 343),
    edge('M957 225 V155', ['HTTP / JSON'], 957, 195),
    edge('M1060 155 H1080 V402 H1070', ['loads datasets', 'filesystem'], 1000, 326),
    edge('M790 350 H815 V403 H845', ['reads data / models', 'writes runs · files'], 708, 418),
    edge('M160 285 V402 H845', ['generation writes RGB / masks / scene records · files'], 440, 426),
  ],
}


// Solid edges come from project.dependencies in the Python package manifests.
// The Java mod is integrated at runtime; it is not a Python package dependency.
export const packages: Graph = {
  boundaries: [
    { x: 10, y: 5, w: 1080, h: 440, label: 'MineSophila repository  [Four packages]' },
    { x: 30, y: 40, w: 715, h: 390, label: 'uv workspace  [Three Python packages]' },
  ],
  boxes: [
    box('fly-brain', 245, 90, 280, 110, ['fly-brain'], 'Package: Python / JAX', ['Models, training and evaluation', 'Perception adapters + navigation'], '#c4a0ed'),
    box('fly-vision', 55, 300, 280, 110, ['fly-vision'], 'Package: Python / NumPy / SciPy', ['Reusable eye encoding', 'Projection + sampling + spectral response'], '#8fcbb7'),
    box('honey-factory-tools', 435, 300, 280, 110, ['honey-factory-tools'], 'Package: Python', ['Simulator client + dataset validation', 'Browser inspector + review tooling'], '#d4c5a7'),
    box('honey-factory', 820, 205, 250, 125, ['honey-factory'], 'Package: Java / Fabric / Gradle', ['Minecraft simulation and control', 'Scene generation + RGB / mask capture', 'Built outside the uv workspace'], '#e6b85c'),
  ],
  edges: [
    edge('M330 200 V240 H195 V300', ['declares dependency on'], 195, 265),
    edge('M440 200 V240 H575 V300', ['declares dependency on'], 575, 265),
    edge('M715 355 H775 V268 H820', ['controls simulator', 'local TCP · runtime link'], 945, 370, true),
  ],
}
