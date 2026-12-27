/** Icons of the instruction tools. */

import type { Component } from "svelte";
import type { InstructionToolName } from "./instruction";
import PackageMoveIcon from "./icons/PackageMoveIcon.svelte";
import PackagePenIcon from "./icons/PackagePenIcon.svelte";
import PackagePlusIcon from "./icons/PackagePlusIcon.svelte";
import PackageXIcon from "./icons/PackageXIcon.svelte";
import TypePenIcon from "./icons/TypePenIcon.svelte";
import TypePlusIcon from "./icons/TypePlusIcon.svelte";
import TypeXIcon from "./icons/TypeXIcon.svelte";
import UserMoveIcon from "./icons/UserMoveIcon.svelte";
import UserPenIcon from "./icons/UserPenIcon.svelte";
import UserPlusIcon from "./icons/UserPlusIcon.svelte";
import UserXIcon from "./icons/UserXIcon.svelte";

export const INSTRUCTION_ICONS: Record<InstructionToolName, Component> = {
  object_add: PackagePlusIcon,
  object_modify: PackagePenIcon,
  object_remove: PackageXIcon,
  object_move: PackageMoveIcon,
  character_add: UserPlusIcon,
  character_modify: UserPenIcon,
  character_remove: UserXIcon,
  character_move: UserMoveIcon,
  text_add: TypePlusIcon,
  text_modify: TypePenIcon,
  text_remove: TypeXIcon,
};
