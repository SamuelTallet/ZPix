<script lang="ts">
	let { value }: { value: string | null } = $props();
</script>

<p>{value}</p>

<style>
	p {
		padding: var(--size-1) var(--size-2);
		font-size: var(--text-lg);
	}
</style>
