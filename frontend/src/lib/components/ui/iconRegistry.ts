/** Lucide icons (ISC), one deep import each so the bundle holds only these. */
import type { LucideIcon } from '@lucide/svelte';
import Activity from '@lucide/svelte/icons/activity';
import ArrowLeft from '@lucide/svelte/icons/arrow-left';
import Bell from '@lucide/svelte/icons/bell';
import BellRing from '@lucide/svelte/icons/bell-ring';
import Bot from '@lucide/svelte/icons/bot';
import Camera from '@lucide/svelte/icons/camera';
import Car from '@lucide/svelte/icons/car';
import Check from '@lucide/svelte/icons/check';
import ChevronDown from '@lucide/svelte/icons/chevron-down';
import ChevronLeft from '@lucide/svelte/icons/chevron-left';
import ChevronRight from '@lucide/svelte/icons/chevron-right';
import CircleAlert from '@lucide/svelte/icons/circle-alert';
import CircleCheck from '@lucide/svelte/icons/circle-check';
import CircleDashed from '@lucide/svelte/icons/circle-dashed';
import Clock from '@lucide/svelte/icons/clock';
import Copy from '@lucide/svelte/icons/copy';
import Cpu from '@lucide/svelte/icons/cpu';
import DollarSign from '@lucide/svelte/icons/dollar-sign';
import Download from '@lucide/svelte/icons/download';
import ExternalLink from '@lucide/svelte/icons/external-link';
import Film from '@lucide/svelte/icons/film';
import Footprints from '@lucide/svelte/icons/footprints';
import HardDrive from '@lucide/svelte/icons/hard-drive';
import House from '@lucide/svelte/icons/house';
import Image from '@lucide/svelte/icons/image';
import Images from '@lucide/svelte/icons/images';
import Info from '@lucide/svelte/icons/info';
import LayoutDashboard from '@lucide/svelte/icons/layout-dashboard';
import Link2 from '@lucide/svelte/icons/link-2';
import LoaderCircle from '@lucide/svelte/icons/loader-circle';
import LogOut from '@lucide/svelte/icons/log-out';
import MessageSquareText from '@lucide/svelte/icons/message-square-text';
import Minus from '@lucide/svelte/icons/minus';
import PawPrint from '@lucide/svelte/icons/paw-print';
import Pencil from '@lucide/svelte/icons/pencil';
import Play from '@lucide/svelte/icons/play';
import Plus from '@lucide/svelte/icons/plus';
import RefreshCw from '@lucide/svelte/icons/refresh-cw';
import ScanSearch from '@lucide/svelte/icons/scan-search';
import Search from '@lucide/svelte/icons/search';
import Send from '@lucide/svelte/icons/send';
import Server from '@lucide/svelte/icons/server';
import Settings from '@lucide/svelte/icons/settings';
import Sparkles from '@lucide/svelte/icons/sparkles';
import Snowflake from '@lucide/svelte/icons/snowflake';
import SquareDashed from '@lucide/svelte/icons/square-dashed';
import Star from '@lucide/svelte/icons/star';
import Tag from '@lucide/svelte/icons/tag';
import Trash2 from '@lucide/svelte/icons/trash-2';
import TriangleAlert from '@lucide/svelte/icons/triangle-alert';
import User from '@lucide/svelte/icons/user';
import Users from '@lucide/svelte/icons/users';
import VideoOff from '@lucide/svelte/icons/video-off';
import Wallet from '@lucide/svelte/icons/wallet';
import X from '@lucide/svelte/icons/x';

export const ICONS = {
  activity: Activity,
  'arrow-left': ArrowLeft,
  bell: Bell,
  'bell-ring': BellRing,
  bot: Bot,
  camera: Camera,
  car: Car,
  check: Check,
  'chevron-down': ChevronDown,
  'chevron-left': ChevronLeft,
  'chevron-right': ChevronRight,
  'circle-alert': CircleAlert,
  'circle-check': CircleCheck,
  'circle-dashed': CircleDashed,
  clock: Clock,
  copy: Copy,
  cpu: Cpu,
  'dollar-sign': DollarSign,
  download: Download,
  'external-link': ExternalLink,
  film: Film,
  footprints: Footprints,
  'hard-drive': HardDrive,
  house: House,
  image: Image,
  images: Images,
  info: Info,
  'layout-dashboard': LayoutDashboard,
  'link-2': Link2,
  'loader-circle': LoaderCircle,
  'log-out': LogOut,
  'message-square-text': MessageSquareText,
  minus: Minus,
  'paw-print': PawPrint,
  pencil: Pencil,
  play: Play,
  plus: Plus,
  'refresh-cw': RefreshCw,
  'scan-search': ScanSearch,
  search: Search,
  send: Send,
  server: Server,
  settings: Settings,
  sparkles: Sparkles,
  snowflake: Snowflake,
  'square-dashed': SquareDashed,
  star: Star,
  tag: Tag,
  'trash-2': Trash2,
  'triangle-alert': TriangleAlert,
  user: User,
  users: Users,
  'video-off': VideoOff,
  wallet: Wallet,
  x: X,
} satisfies Record<string, LucideIcon>;

export type IconName = keyof typeof ICONS;
